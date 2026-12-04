#!/usr/bin/env python3
"""Run: streamlit run app.py. Keep simulation_3.py and output/current_state.csv nearby."""
from pathlib import Path
from copy import deepcopy
import importlib.util
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ENGINE = next((p for p in (ROOT/'simulation_3.py', ROOT/'simulation_3(1).py') if p.exists()), None)
st.set_page_config(page_title='Simplify 2027 | Decision Tool', page_icon='🏦', layout='wide')
if ENGINE is None:
    st.error('Place simulation_3.py beside app.py.'); st.stop()
spec = importlib.util.spec_from_file_location('shared_simulation', ENGINE)
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
PRESETS = {'A: Strict': (7,6,False,.35,6,6,7), 'B: Recommended': (7,6,True,.40,4,4,7), 'C: Exemptions': (7,6,True,.50,3,3,9)}
KEYS = ['layer_cap','min_span','count_contingents','redeploy_rate','irm_min_span','cib_min_span','cbl_layer_cap']

@st.cache_data
def load_baseline(path, modified):
    return pd.read_csv(path, keep_default_na=False)

@st.cache_data(show_spinner='Running shared simulation engine…')
def run_policy(df, params, sev_mult, engine_version):
    cfg = deepcopy(sim.CONFIG)
    cfg['severance_months_by_country'] = {k:v*sev_mult for k,v in cfg['severance_months_by_country'].items()}
    return sim.run_redesign(df, cfg, sim.SEED_DEFAULT, **params)

def screen(a,b):
    if len(a)==0 or len(b)==0: return np.nan,np.nan
    p,q = a.mean(),b.mean()
    ratio = min(p,q)/max(p,q) if max(p,q)>0 else np.nan
    pooled = (a.sum()+b.sum())/(len(a)+len(b))
    se = np.sqrt(pooled*(1-pooled)*(1/len(a)+1/len(b)))
    return ratio, (p-q)/se if se else 0.0

def audit_table(base,future):
    d = base.loc[base.in_scope & base.is_manager,['employee_id','unit','gender','age']].merge(future[['employee_id','action','is_manager']],on='employee_id',validate='one_to_one')
    d['Employment'] = d.action.ne('Exited').astype(int)
    d['Management role'] = (d.is_manager & d.action.ne('Exited')).astype(int)
    rows=[]
    for unit in ['All in scope']+sorted(d.unit.unique()):
        sub=d if unit=='All in scope' else d[d.unit==unit]
        for outcome in ['Employment','Management role']:
            for label,mask1,mask2 in [('Gender',sub.gender.eq('Female'),sub.gender.eq('Male')),('Age 40+',sub.age.ge(40),sub.age.lt(40))]:
                a,b=sub.loc[mask1,outcome],sub.loc[mask2,outcome]; r,z=screen(a,b)
                rows.append({'Unit':unit,'Outcome':outcome,'Comparison':label,'Group 1 n':len(a),'Group 2 n':len(b),'Group 1 retention':a.mean(),'Group 2 retention':b.mean(),'Ratio':r,'Z':z,'Screen':'Insufficient data' if pd.isna(r) or pd.isna(z) else 'Review' if r<.8 or abs(z)>1.96 else 'No flag'})
    return pd.DataFrame(rows)

def main():
    st.title('Simplify 2027 — Operating Committee Decision Tool')
    st.caption('Synthetic workforce | 30 Sep 2026 baseline | Shared simulation_3 engine | Seed 20260930')
    path=next((p for p in (ROOT/'output/current_state.csv',ROOT/'current_state.csv',ROOT/'current_state(1).csv') if p.exists()),None)
    if path is None:
        st.error('Generate current_state.csv using python simulation_3.py, or place the baseline CSV beside this app.'); st.stop()
    df=load_baseline(str(path),path.stat().st_mtime_ns)
    def apply_preset(name):
        st.session_state.update(dict(zip(KEYS,PRESETS[name]))); st.session_state['sev_mult']=1.0
    if 'layer_cap' not in st.session_state: apply_preset('B: Recommended')
    st.sidebar.header('Policy presets')
    for name in PRESETS: st.sidebar.button(name,on_click=apply_preset,args=(name,),use_container_width=True)
    st.sidebar.header('Structural parameters')
    st.sidebar.slider('Firm-wide layer cap',5,12,key='layer_cap')
    st.sidebar.slider('General minimum span',3,10,key='min_span')
    st.sidebar.checkbox('Credit contingent workers (policy only)',key='count_contingents')
    st.sidebar.slider('IRM minimum span (entire unit)',3,10,key='irm_min_span')
    st.sidebar.slider('CIB minimum span (entire unit)',3,10,key='cib_min_span')
    st.sidebar.slider('CBL layer cap (unit override)',5,12,key='cbl_layer_cap')
    st.sidebar.slider('Redeployment share',0.,.8,step=.05,key='redeploy_rate')
    st.sidebar.slider('Severance package multiplier',.5,1.5,step=.1,key='sev_mult')
    params={k:st.session_state[k] for k in KEYS}; mult=st.session_state.sev_mult
    st.sidebar.caption('Unit overrides are explicit policy exceptions, not changes to board mandates.')
    f,m=run_policy(df,params,mult,ENGINE.stat().st_mtime_ns)
    active=f[f.in_scope & f.action.ne('Exited')]; mgr=active[active.is_manager]; base=df[df.in_scope]
    floors=mgr.unit.map({'Independent Risk Management':params['irm_min_span'],'Corporate & Investment Banking':params['cib_min_span']}).fillna(params['min_span'])
    effective=mgr.span+(mgr.contingent_reports if params['count_contingents'] else 0)
    st.subheader('Board mandate scorecard')
    cols=st.columns(4)
    for col,label,val,ok in zip(cols,['Maximum layer ≤ 7','Average span ≥ 8','Minimum span ≥ 6','Management cost reduction ≥ 25%'],[str(m['max_layer_after']),f"{m['avg_span_after']:.2f}",f"{m['min_span_compliance_pct']:.2f}%",f"{m['manager_cost_reduction_pct']:.2f}%"],[m['max_layer_after']<=7,m['avg_span_after']>=8,m['managers_below_6']==0,m['cost_target_met']]):
        col.metric(label,val); col.write('PASS' if ok else 'REVIEW — not fully compliant')
    st.caption(f"{m['managers_below_6']:,} below six employee reports; {m['executive_exceptions_required']:,} executive and {m['non_executive_span_violations']:,} other cases. No exceptions presumed approved. {int((effective<floors).sum()):,} below selected effective-span floors.")
    cols=st.columns(4)
    for col,label,key in zip(cols,['Management cost reduction','Annual payroll savings','One-time severance','Full-year savings less severance'],['manager_cost_reduction_M','gross_annual_savings_M','severance_cost_M','net_annualized_savings_M']): col.metric(label,f"${m[key]:,.1f}M")
    st.caption('Redeployment is salary-neutral; no vacancy credit. Full-year savings are not realized calendar-2027 savings.')
    cols=st.columns(4)
    for col,label,key in zip(cols,['Active employees','Active managers','Redeployed to IC','Exited'],['future_headcount','future_managers','redeployed_to_ic','exited']): col.metric(label,f"{m[key]:,}")
    t1,t2,t3,t4=st.tabs(['Business unit impact','Layers & spans','Adverse impact & attrition','Audit & export'])
    with t1:
        rows=[]
        for u,b in base.groupby('unit'):
            a=active[active.unit==u]; g=a[a.is_manager]; allu=f[f.in_scope & f.unit.eq(u)]; bm=b[b.is_manager]; gross=allu.loc[allu.action.eq('Exited'),'loaded_cost'].sum()/1e6; sev=allu.severance_cost.sum()/1e6
            rows.append({'Unit':u,'Before employees':len(b),'After employees':len(a),'Before managers':len(bm),'After managers':len(g),'Exited':int(allu.action.eq('Exited').sum()),'Redeployed':int(allu.action.eq('Redeployed_to_IC').sum()),'Max layer':a.layer.max(),'Avg span':g.span.mean(),'Below 6':int(g.span.lt(6).sum()),'Above 15':int(g.span.gt(15).sum()),'Management cost reduction $M':(bm.loaded_cost.sum()-g.loaded_cost.sum())/1e6,'Annual savings $M':gross,'Severance $M':sev,'Full-year less severance $M':gross-sev})
        units=pd.DataFrame(rows); st.dataframe(units.round(2),hide_index=True); st.bar_chart(units.set_index('Unit')[['Before managers','After managers']])
    with t2:
        st.subheader('Active headcount by reporting layer'); st.bar_chart(pd.DataFrame({'Before':base.layer.value_counts(),'After':active.layer.value_counts()}).fillna(0).sort_index())
        st.subheader('Employee direct-report span distribution (%)')
        def buckets(s): return pd.cut(s,[0,3,7,14,np.inf],labels=['1–3','4–7','8–14','15+']).value_counts(normalize=True,sort=False)*100
        st.bar_chart(pd.DataFrame({'Before':buckets(base.loc[base.is_manager,'span']),'After':buckets(mgr.span)}))
        irm=mgr[mgr.unit.eq('Independent Risk Management')]; st.write(f"Above 15 reports: {int(mgr.span.gt(15).sum()):,}; maximum span: {mgr.span.max()}; IRM average: {irm.span.mean():.2f}; IRM above six: {int(irm.span.gt(6).sum()):,}.")
        st.caption('Soft ceiling and CRO maximum are diagnostics, not enforced constraints.')
    with t3:
        st.write('Separate employment and management-role retention screens. Group 1 = female or age 40+; group 2 = male or under 40. Flag ratio below 0.80 OR |Z| above 1.96. Synthetic screening is not legal clearance.')
        audit=audit_table(df,f); st.dataframe(audit.round(3),hide_index=True)
        st.write(f"Retained top-rated managers: {m['retained_top_managers']:,}; normal expected attrition: {m['top_mgr_attrition_baseline_12m']:,}; post-redesign: {m['top_mgr_attrition_12m']:,}; incremental: {m['incremental_top_mgr_attrition']:,}.")
    with t4:
        st.write('All summary metrics from the shared engine. Exited rows remain in the audit export; filter action != Exited for the active hierarchy. Stored OC attribution and titles are baseline labels, not validated future assignments.')
        st.dataframe(pd.DataFrame([m]).T.rename(columns={0:'Value'}).astype(str))
        st.write('Assumed severance months:',{k:round(v*mult,2) for k,v in sim.CONFIG['severance_months_by_country'].items()})
        st.download_button('Download future-state audit CSV',f.to_csv(index=False).encode(), 'future_state_custom.csv','text/csv')
        st.download_button('Download complete scenario metrics',pd.DataFrame([{**params,'severance_multiplier':mult,**m}]).to_csv(index=False),'scenario_metrics.csv','text/csv')
        st.download_button('Download adverse impact screens',audit.to_csv(index=False),'adverse_impact.csv','text/csv')
        st.caption('Internal Audit excluded. Synthetic age/tenure combinations, vacancy capacity, branch-level spans and actual legal obligations require validation.')

if __name__=='__main__': main()
