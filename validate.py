"""Run with python validate.py to check the two planning modules."""
import numpy as np

from coverage_planning import coverage_grid, inset_polygon, lawnmower
from motion import build_legs, closest_approach, trajectory


def simulate(points, mode, radius=2):
    legs = build_legs(points,[True]*(len(points)-1),mode,radius)
    return legs, trajectory(legs,2,2,1,1,1,radius,1)


square = np.array([[0,0],[20,0],[20,20],[0,20]])
path, spacing = lawnmower(square,5)
assert len(path)==8 and spacing==5
assert np.allclose(path[:4],[[0,2.5],[20,2.5],[20,7.5],[0,7.5]])
assert np.allclose(inset_polygon(square,20,20,1).min(axis=0),[1,1])
_,_,visits,_ = coverage_grid([(path,[True]*7)],20,20,5,0.5)
assert (visits==1).all()
_,_,visits,_ = coverage_grid([(path,[True]*7)]*2,20,20,5,0.5)
assert (visits==2).all()
_,_,visits,_ = coverage_grid([(path,[True]*7)],20,20,2,0.5)
assert (visits==0).any()
triangle = [[0,0],[20,0],[0,20]]
path, _ = lawnmower(triangle,5,1)
assert (path >= 0).all() and (path.sum(axis=1) <= 20+1e-8).all()

_, straight = simulate([[0,0],[10,0]],"pivot")
assert np.isclose(straight[0][-1],7)
_, short = simulate([[0,0],[1,0]],"pivot")
assert np.isclose(short[0][-1],2)
_, pivot = simulate([[0,0],[10,0],[10,10]],"pivot")
assert np.isclose(np.diff(pivot[0])[pivot[5]].sum(),np.pi/2)
assert np.allclose(pivot[3][1:][pivot[5]],0)
legs, arc = simulate([[0,0],[10,0],[10,10],[0,10]],"arc")
assert np.isclose(sum(l.length for l in legs),22+2*np.pi)
assert np.allclose(arc[1][-1],[0,10])
assert np.all(np.diff(arc[0])>0)
assert np.all(np.diff(arc[3])/np.diff(arc[0]) <= 1.00001)
assert np.max(arc[3][1:][arc[5]]) <= np.sqrt(2)+1e-8
try:
    simulate([[0,0],[10,0],[10,3],[0,3]],"arc")
except ValueError:
    pass
else:
    raise AssertionError("The two radius-2 turns cannot fit in 3 metres.")
_, west_east = simulate([[-10,0],[10,0]],"pivot")
_, south_north = simulate([[0,-10],[0,10]],"pivot")
assert closest_approach(west_east,south_north)[0] < 1e-8
delayed = (south_north[0]+5,*south_north[1:])
assert closest_approach(west_east,delayed)[0] > 2
print("Passed coverage, clipping, pivot, arc, timing, and separation checks.")

from algorithms.partitioning import deployment_fan, fan_partition, calculate_area
for axis in (0,1):
    for start in ([0,0],[20,0],[0,20],[20,20]):
        baseline,_=lawnmower(square,5,axis)
        chosen,_=lawnmower(square,5,axis,start=start)
        assert np.linalg.norm(chosen[0]-start) <= np.linalg.norm(baseline[0]-start)+1e-9
        assert sorted(map(tuple,chosen)) == sorted(map(tuple,baseline))
    for starts in (np.array([[10,90],[50,90],[90,90]]),np.array([[90,10],[10,90],[50,50]])):
        regions=deployment_fan(100,100,starts,5,axis,1)
        assert all(np.isclose(calculate_area(p),10000/3) for p in regions)
        def cost(regions):
            return sum(np.linalg.norm(lawnmower(inset_polygon(np.array(p),100,100,1),5,axis,start=s)[0][0]-s) for p,s in zip(regions,starts))
        assert cost(regions)<=cost(fan_partition(100,100))+1e-8
print('Passed deployment-aware entry and fan checks.')
