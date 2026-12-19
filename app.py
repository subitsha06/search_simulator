import streamlit as st
import numpy as np
from pathlib import Path
from itertools import combinations
from streamlit.components.v1 import declare_component
from algorithms.partitioning import partition_area, calculate_area, deployment_fan
from coverage_planning import lawnmower, inset_polygon, coverage_grid
from motion import build_legs, trajectory, closest_approach

st.set_page_config(page_title='HYDRASEEK',layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;padding-bottom:1rem} div[data-testid="stVerticalBlock"]{gap:.55rem}</style>''',unsafe_allow_html=True)
st.title('HYDRASEEK · P0.4')
st.caption('Multi-ASV mission planning and simulation')
map_component=declare_component('mission_map',path=str(Path(__file__).parent/'deployment_map'))
# Process drag events before creating coordinate widgets.
event=st.session_state.get('mission_map')
if isinstance(event,dict) and event.get('nonce')!=st.session_state.get('last_drag'):
    st.session_state.last_drag=event['nonce']
    i=event['index']; st.session_state[f'x{i}'],st.session_state[f'y{i}']=event['position']
main,results,compare=st.tabs(['Simulator','Results','Compare'])
with main:
    left,right=st.columns([7,3])
    with right:
        with st.container(border=True):
            st.markdown('**Mission configuration**')
            env,deploy,alg,param=st.tabs(['Lake','Deploy','Algorithms','Parameters'])
            with env:
                width=st.number_input('Lake X (m)',30,1500,100)
                height=st.number_input('Lake Y (m)',30,1500,100)
                st.caption('Map layers are controlled directly above the lake.')
            with deploy:
                starts=[]; headings=[]
                for i in range(3):
                    st.caption(f'ASV {i+1}')
                    a,b=st.columns(2)
                    for k,limit,default in [('x',width,(i+.5)*width/3),('y',height,.05*height)]:
                        key=f'{k}{i}'
                        st.session_state[key]=float(np.clip(st.session_state.get(key,default),0,limit))
                    x=a.number_input('X (m)',0.,float(width),key=f'x{i}')
                    y=b.number_input('Y (m)',0.,float(height),key=f'y{i}')
                    starts.append(np.array([x,y])); headings.append(None)
                st.caption('Drag vessels on the map or enter coordinates here.')
            with alg:
                partition_method=st.selectbox('1 · Partition',['Vertical strips','Horizontal strips','Fan-shaped partition','Voronoi'])
                axis=['East–west','North–south'].index(st.selectbox('2 · Boustrophedon sweep',['East–west','North–south'],index=1))
                def mini(path):
                    st.markdown(f'<svg viewBox="0 0 160 42" width="150" height="42"><path d="{path}" fill="none" stroke="#198674" stroke-width="2"/></svg>',unsafe_allow_html=True)
                mini('M10 35 V7 H30 V35 H50 V7 H70 V35 H90 V7' if axis else 'M10 7 H145 V15 H10 V23 H145 V31 H10')
                view=st.selectbox('3 · Motion',['Geometric','Stop and pivot','Circular arcs'])
                mini('M10 35 H80 Q100 35 100 15 V5' if view=='Circular arcs' else 'M10 35 H100 V5')
                st.caption({'Geometric':'Ideal sharp corners','Stop and pivot':'Stop, rotate, accelerate','Circular arcs':'Radius-constrained fillets'}[view])
            with param:
                cov,mot,safe,sim=st.tabs(['Coverage','Motion','Safety','Grid'])
                with cov:
                    spacing=st.number_input('Lane spacing (m)',.1,150.,1.,.1,help='Designed maximum spacing; optimise against sweep and tracking error.')
                    physical=st.number_input('Assumed hull sweep (m)',.1,60.,1.,.1,help='Measure hull envelope and confirm competition definition.')
                    sensor=st.number_input('Assumed sensor sweep (m)',.1,150.,1.,.1,help='Measure detection versus lateral offset, depth and speed.')
                    st.caption('All sweep values provisional. Lane spacing is a design variable.')
                with mot:
                    scan_speed=st.number_input('Search speed (m/s)',.1,10.,5.,.1,help='Sensor detection and tracking tests.')   
                    radius=st.number_input('Turn radius (m)',.1,100.,.5,.1,help='Measure turning circles at different speeds.')
                    pivot_enabled=st.checkbox('Assume pivot capability',True,help='Verify independent reverse thrust and pivot drift.')
                    transit_speed=st.number_input('Transit speed (m/s)',.1,10.,1.,help='Measure steady straight-line speed.')
                    acceleration=st.number_input('Acceleration (m/s²)',.05,5.,.4,help='Fit slope of measured speed versus time.')
                    braking=st.number_input('Deceleration (m/s²)',.05,5.,.4,help='Measure controlled stopping; enter positive magnitude.')
                    lateral=st.number_input('Lateral acceleration (m/s²)',.05,5.,.4,help='Derive v²/R from stable turning trials.')
                    yaw_rate=st.number_input('Yaw rate (°/s)',1.,180.,30.,help='Measure gyro heading change per second during pivots.')
                    st.caption('Motion values are unvalidated assumptions.')
                with safe:
                    clearance=st.number_input('Shore clearance (m)',0.,20.,.5,help='Hull envelope plus tracking and safety margins.')
                    separation=st.number_input('Separation (m)',.1,30.,2.,help='Combined hull envelopes plus relative tracking and stopping margins.')
                with sim:
                    cell=st.number_input('Grid cell (m)',.1,20.,.5,.1,help='Choose by grid convergence and runtime; not a hardware value.')
            execute=st.button('Run simulation',type='primary',use_container_width=True)
            st.caption('Changing settings invalidates previous results.')
def ideal(points, mask):
    length = np.linalg.norm(np.diff(points,axis=0),axis=1)
    return (np.r_[0,np.cumsum(length/np.where(mask,scan_speed,transit_speed))],
            points,None,None,mask,np.zeros(len(mask),dtype=bool))

def run(mode):
    tracks, rows, issues = [], [], []
    minimum = float("inf")
    for i, (points, mask) in enumerate(zip(routes,masks)):
        try:
            if mode == "Geometric":
                track = ideal(points,mask)
                lengths = np.linalg.norm(np.diff(points,axis=0),axis=1)
                legs = build_legs(points,mask,"pivot",radius)
                status = "Ideal geometry"
                turns = [leg.turn for leg in legs if leg.turn]
                distances = (lengths[mask].sum(),lengths[~mask].sum())
            else:
                if mode == "Stop and pivot" and not pivot_enabled:
                    raise ValueError("Pivot capability is disabled.")
                legs = build_legs(points,mask,"pivot" if mode=="Stop and pivot" else "arc",
                                  radius,headings[i])
                track = trajectory(legs,scan_speed,transit_speed,acceleration,braking,
                                   np.deg2rad(yaw_rate),radius,lateral)
                turns = [leg.turn for leg in legs if leg.turn]
                distances = (sum(leg.length for leg in legs if leg.scan),
                             sum(leg.length for leg in legs if not leg.scan))
                status = "Passes modelled checks"
            p = track[1]
            if (p < clearance-1e-8).any() or (p > [width-clearance,height-clearance]).any():
                status = "Shore clearance violation"
            tracks.append(track)
            rows.append(dict(ASV=i+1,Status=status,Seconds=round(track[0][-1],2),
                             **{"Scanning m":round(distances[0],2),"Transit m":round(distances[1],2),
                                "Turn count":len(turns),"Heading change °":round(np.rad2deg(np.abs(turns).sum()),2),
                                "Turning s":round(np.diff(track[0])[track[5]].sum(),2)}))
        except ValueError as error:
            tracks.append(None)
            rows.append(dict(ASV=i+1,Status=str(error)))
    for i,j in combinations(range(3),2):
        if tracks[i] is not None and tracks[j] is not None:
            distance, time = closest_approach(tracks[i],tracks[j])
            minimum=min(minimum,distance)
            if distance < separation:
                issues.append(f"ASVs {i+1} and {j+1} approach within {distance:.2f} m at {time:.1f} s.")
    return tracks,rows,issues,minimum

@st.cache_data(show_spinner="Estimating coverage on the lake grid…", max_entries=36)
def compute_coverage(tracks, width, height, sweep, cell):
    # Merge successive straight samples to avoid repeating their grid calculations.
    compact = []
    for points, mask in tracks:
        u=np.diff(points,axis=0)
        cross=u[:-1,0]*u[1:,1]-u[:-1,1]*u[1:,0]
        changes=(mask[:-1]!=mask[1:]) | (np.abs(cross)>1e-8) | (np.sum(u[:-1]*u[1:],axis=1)<0)
        kept=np.r_[0,np.flatnonzero(changes)+1,len(points)-1]
        compact.append((points[kept],mask[kept[:-1]]))
    return coverage_grid(compact,width,height,sweep,cell)

# Plan geometry on every configuration change; expensive evaluation only on demand.
key=repr((width,height,partition_method,[p.tolist() for p in starts],axis,spacing,physical,sensor,cell,scan_speed,view,radius,pivot_enabled,transit_speed,acceleration,braking,lateral,yaw_rate,clearance,separation))
error=None; regions=[]; routes=[]; masks=[]; areas=[]; lane_details=[]
try:
    if (width/spacing+height/spacing)*3>40000: raise ValueError('Too many lanes; increase spacing.')
    raw_regions = (deployment_fan(width,height,starts,spacing,axis,clearance)
                   if partition_method == 'Fan-shaped partition' else
                   partition_area(partition_method,width,height,[tuple(p) for p in starts]))
    regions=[np.asarray(p,float) for p in raw_regions]
    areas=[calculate_area(p) for p in regions]
    if min(areas)<=0: raise ValueError('Empty search region')
    if (width/spacing+height/spacing)*3>40000: raise ValueError('Too many lanes; increase spacing.')
    for start,poly in zip(starts,regions):
        path,actual_spacing=lawnmower(inset_polygon(poly,width,height,clearance),spacing,axis,start=start)
        lane_details.append({'ASV':len(lane_details)+1,'Actual lane spacing m':actual_spacing,'Nominal physical overlap width m':max(0,physical-actual_spacing),'Nominal sensor overlap width m':max(0,sensor-actual_spacing)})
        transit=np.linalg.norm(start-path[0])>1e-8
        routes.append(np.vstack([start,path]) if transit else path)
        masks.append(np.array(([False] if transit else [])+[True]*(len(path)-1)))
except ValueError as exc: error=str(exc)

def evaluate(name):
    tracks,rows,issues,minimum=run(name)
    summary={'Model':name,'Status':'Incomplete'}; estimates={}
    if all(t is not None for t in tracks):
        summary.update({'Status':'Violations flagged' if issues or any('violation' in r['Status'] for r in rows) else 'Computed','Mission s':max(t[0][-1] for t in tracks),'Distance m':sum(r['Scanning m']+r['Transit m'] for r in rows),'Turns':sum(r['Turn count'] for r in rows)})
        if np.ceil(width/cell)*np.ceil(height/cell)<=5_000_000:
            for label,sweep in [('Physical',physical),('Sensor',sensor)]:
                x,y,v,a=compute_coverage([(t[1],t[4]) for t in tracks],width,height,sweep,cell)
                summary[label+' %']=float(100*np.mean(v>0)); estimates[label]=(x,y,v)
                summary[label+' overlap %']=float(100*np.mean(v>1))
                summary[label+' missed m²']=float(np.sum(v==0)*a)
            summary['Minimum separation m']=minimum
        else: issues.append('Coverage grid exceeds 5 million cells; increase grid cell size.')
    return tracks,rows,issues,minimum,summary,estimates
if st.session_state.get('run_key')!=key:
    st.session_state.pop('evaluation',None); st.session_state.pop('comparison',None)
if execute and not error:
    with st.spinner('Evaluating selected mission…'):
        st.session_state.evaluation=evaluate(view); st.session_state.run_key=key; st.session_state.run_id=st.session_state.get('run_id',0)+1
active,rows,issues,minimum,summary,estimates=st.session_state.get('evaluation',([],[],[],None,{},{}))
# Motion preview uses actual fillet geometry, without expensive time sampling.
preview=[]; preview_errors=[]
if not error:
    for i,(p,m) in enumerate(zip(routes,masks)):
        try:
            if view=='Circular arcs':
                legs=build_legs(p,m,'arc',radius)
                preview.append(np.array([leg.position(f) for leg in legs for f in (np.linspace(0,1,12) if leg.centre is not None else [0,1])]).tolist())
            else: preview.append(p.tolist())
        except ValueError as exc: preview.append([]); preview_errors.append(f'ASV {i+1}: {exc}')
with main:
    with left:
        if error: st.warning(error)
        payload=[]
        for t in active:
            if t is None: payload.append(None); continue
            # Preserve all motion samples, including stationary rotations.
            h=t[2]
            if h is None:
                d=np.diff(t[1],axis=0); h=np.r_[np.arctan2(d[:,1],d[:,0]),np.arctan2(d[-1,1],d[-1,0])]
            payload.append(dict(t=t[0].tolist(),p=t[1].tolist(),h=h.tolist(),v=t[3].tolist() if t[3] is not None else None,scan=t[4].tolist(),turn=t[5].tolist()))
        map_component(width=width,height=height,positions=[p.tolist() for p in starts],regions=[p.tolist() for p in regions],paths=[p.tolist() for p in routes],masks=[m.tolist() for m in masks],preview=preview,tracks=payload,physical=physical,sensor=sensor,cell=cell,axis=axis,spacing=spacing,lane_details=lane_details,mode=view,partition=partition_method,radius=radius,locked=bool(active),mission_key=key,autoplay=st.session_state.get('run_id',0) if active else 0,key='mission_map',default=None)
        if active and st.button('Edit deployment / clear replay'):
            st.session_state.pop('evaluation',None); st.rerun()
        if preview_errors: st.warning(' · '.join(preview_errors))
        if issues: st.warning(' · '.join(issues))
    a,b,c,d=st.columns(4)
    a.metric('Physical coverage',f"{summary['Physical %']:.2f}%" if 'Physical %' in summary else '—')
    b.metric('Mission time',f"{summary['Mission s']/3600:.2f} h" if 'Mission s' in summary else '—')
    c.metric('Distance',f"{summary['Distance m']/1000:.2f} km" if 'Distance m' in summary else '—')
    d.metric('Turns',summary.get('Turns','—'))
    a,b,c,d=st.columns(4)
    a.metric('Sensor coverage',f"{summary['Sensor %']:.2f}%" if 'Sensor %' in summary else '—')
    b.metric('Physical overlap',f"{summary['Physical overlap %']:.2f}%" if 'Physical overlap %' in summary else '—')
    c.metric('Missed physical area',f"{summary['Physical missed m²']:.1f} m²" if 'Physical missed m²' in summary else '—')
    d.metric('Minimum separation',f"{summary['Minimum separation m']:.2f} m" if 'Minimum separation m' in summary else '—')
    st.caption('Overlap counts cells scanned by multiple ASVs; same-ASV lane overlap is not yet counted. Coverage is a cell-centre estimate, not proof of continuous coverage. All hardware parameters are assumptions.')
with results:
    st.write('Lane geometry (straight interior, nominal)')
    st.dataframe(lane_details)
    st.write('Assigned regions')
    st.dataframe([{'ASV':i+1,'Area m²':a,'Allocation %':100*a/(width*height)} for i,a in enumerate(areas)])
    if rows: st.dataframe(rows); st.write(summary)
    else: st.info('Run a simulation to see mission results.')
with compare:
    if st.button('Compare all three motion models',disabled=bool(error)):
        with st.spinner('Evaluating motion models…'):
            st.session_state.comparison=[evaluate(n)[4] for n in ['Geometric','Stop and pivot','Circular arcs']]; st.session_state.run_key=key
    if 'comparison' in st.session_state: st.dataframe(st.session_state.comparison)
    else: st.info('Comparison is calculated only when requested.')
