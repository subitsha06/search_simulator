"""Kinematic motion models. Paths start and finish at rest."""
from dataclasses import dataclass
import numpy as np


def angle(vector):
    return np.arctan2(vector[1], vector[0])


def wrap(radians):
    return (radians + np.pi) % (2*np.pi) - np.pi


@dataclass(frozen=True)
class Leg:
    start: np.ndarray
    end: np.ndarray
    heading: float
    length: float
    scan: bool
    turn: float = 0
    centre: np.ndarray | None = None

    def position(self, fraction):
        if self.centre is None:
            return self.start + (self.end-self.start)*fraction
        offset = self.start-self.centre
        theta = angle(offset) + self.turn*fraction
        return self.centre + np.linalg.norm(offset)*np.array([np.cos(theta), np.sin(theta)])


def build_legs(points, scanning, mode, radius, initial_heading=None):
    """Trim both sides of each corner. Reject turns whose trims compete."""
    points = np.asarray(points, dtype=float)
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("Consecutive waypoints must be distinct.")
    headings = np.arctan2(vectors[:,1], vectors[:,0])
    turns = wrap(np.diff(headings))
    trims = np.zeros(len(points))
    if mode == "arc":
        if np.any(np.abs(turns) > np.pi-1e-7):
            raise ValueError("A 180° reversal cannot use a tangent fillet.")
        trims[1:-1] = radius*np.tan(np.abs(turns)/2)
        if np.any(trims[:-1]+trims[1:] > lengths+1e-8):
            raise ValueError("The minimum turning radius does not fit adjacent waypoints.")
    legs = []
    if initial_heading is not None:
        initial_turn = wrap(headings[0]-initial_heading)
        if abs(initial_turn) > 1e-8:
            if mode == "arc":
                raise ValueError("Arc mode requires initial alignment with the first segment.")
            legs.append(Leg(points[0], points[0], initial_heading, 0, False, initial_turn))
    for i, (a,b) in enumerate(zip(points, points[1:])):
        unit = vectors[i]/lengths[i]
        start, end = a+trims[i]*unit, b-trims[i+1]*unit
        length = lengths[i]-trims[i]-trims[i+1]
        if length > 1e-8:
            legs.append(Leg(start,end,headings[i],length,bool(scanning[i])))
        if i == len(turns) or abs(turns[i]) < 1e-8:
            continue
        turn = turns[i]
        if mode == "pivot":
            legs.append(Leg(b,b,headings[i],0,False,turn))
        else:
            normal = np.array([-unit[1],unit[0]])*np.sign(turn)
            next_start = b + trims[i+1]*vectors[i+1]/lengths[i+1]
            legs.append(Leg(end,next_start,headings[i],radius*abs(turn),
                            bool(scanning[i] and scanning[i+1]),turn,end+radius*normal))
    return legs


def trajectory(legs, scan_speed, transit_speed, accel, brake, yaw_rate,
               radius, lateral_accel, sample_distance=1.0):
    """Return time, positions, heading and speed, plus per-interval flags."""
    caps = [min(scan_speed if leg.scan else transit_speed,
                np.sqrt(radius*lateral_accel) if leg.centre is not None else np.inf)
            if leg.length else 0 for leg in legs]
    speeds = np.array([0., *[min(a,b) for a,b in zip(caps,caps[1:])], 0.])
    for i, leg in enumerate(legs):
        speeds[i+1] = min(speeds[i+1], np.sqrt(speeds[i]**2+2*accel*leg.length))
    for i in reversed(range(len(legs))):
        speeds[i] = min(speeds[i], np.sqrt(speeds[i+1]**2+2*brake*legs[i].length))
    times, positions, headings, velocity = [0.], [legs[0].start], [legs[0].heading], [0.]
    scanning, turning = [], []
    for i, leg in enumerate(legs):
        if leg.length:
            u, v = speeds[i:i+2]
            peak = min(caps[i], np.sqrt((2*accel*brake*leg.length+brake*u*u+accel*v*v)/(accel+brake)))
            ramp = max(0., (peak**2-u**2)/(2*accel))
            coast_end = min(leg.length, leg.length-max(0.,(peak**2-v**2)/(2*brake)))
            distances = np.unique(np.r_[np.linspace(0,leg.length,max(2,int(np.ceil(leg.length/sample_distance)))+1),
                                        np.clip([ramp,coast_end],0,leg.length)])
            # Round-off can place a ramp boundary almost on a sample.
            distances = np.r_[0.,distances[1:-1][(np.diff(distances)[:-1]>1e-10)
                                                  & (distances[1:-1]<leg.length-1e-10)],
                              leg.length]
            values = np.minimum.reduce([np.sqrt(u*u+2*accel*distances),
                                        np.sqrt(v*v+2*brake*(leg.length-distances)),
                                        np.full(len(distances),peak)])
            duration = 2*np.diff(distances)/(values[1:]+values[:-1])
            fractions, sample_speeds = distances[1:]/leg.length, values[1:]
        else:
            count = max(1,int(np.ceil(abs(leg.turn)/0.1)))
            duration = np.full(count,abs(leg.turn)/yaw_rate/count)
            fractions, sample_speeds = np.arange(1,count+1)/count, np.zeros(count)
        for dt, fraction, speed in zip(duration,fractions,sample_speeds):
            times.append(times[-1]+dt)
            positions.append(leg.position(fraction))
            headings.append(wrap(leg.heading+leg.turn*fraction))
            velocity.append(speed)
            scanning.append(leg.scan)
            turning.append(bool(leg.turn))
    return tuple(map(np.asarray,(times,positions,headings,velocity,scanning,turning)))


def closest_approach(first, second):
    """Exact minimum for linearly interpolated samples on a shared timeline."""
    time = np.union1d(first[0], second[0])
    def interpolate(track):
        return np.column_stack([np.interp(time,track[0],track[1][:,axis]) for axis in (0,1)])
    relative = interpolate(first)-interpolate(second)
    delta = np.diff(relative,axis=0)
    squared = np.sum(delta**2,axis=1)
    fraction = np.divide(-np.sum(relative[:-1]*delta,axis=1),squared,
                         out=np.zeros_like(squared),where=squared>0).clip(0,1)
    distance = np.linalg.norm(relative[:-1]+delta*fraction[:,None],axis=1)
    i = distance.argmin()
    return distance[i], time[i]+fraction[i]*(time[i+1]-time[i])
