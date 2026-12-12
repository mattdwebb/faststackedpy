import numpy as np
import pandas as pd
import pytest
from faststackedpy import fit,prepare_estimator,StackedError


def sample(mode):
    rng=np.random.default_rng(193)
    c=np.repeat(np.arange(12),8*9); t=np.tile(np.repeat(np.arange(1,9),9),12)
    u=np.repeat(np.arange(12),8*9)*9+np.tile(np.arange(9),12*8)
    g=np.where(c<2,4,np.where(c<4,6,np.inf))
    x=rng.normal(size=len(c)); y=.2*c+.3*t+.4*x+rng.normal(size=len(c))
    w=1+(u%3)*.3 if mode=='panel' else 1+rng.random(len(c))
    return pd.DataFrame(dict(c=c,t=t,u=u,g=g,x=x,y=y,w=w))


@pytest.mark.parametrize('mode',['rcs','panel'])
@pytest.mark.parametrize('control',['both','never_treated','not_yet_treated'])
@pytest.mark.parametrize('covariates',[[],['x']])
def test_compressed_assignment_and_deletion(mode,control,covariates):
    d=sample(mode); args=dict(y='y',time='t',cluster='c',unit='u' if mode=='panel' else None,
        gvar='g',covariates=covariates,event_window=(-2,1),data_mode=mode,weights='w',control_group=control)
    p=prepare_estimator(d,**args); rng=np.random.default_rng(56)
    for a in [p.cohorts,rng.permutation(p.cohorts)]:
        f=d.assign(g=d.c.map(dict(zip(p.cluster_ids,a))))
        for omit in [None,*p.cluster_ids]:
            q=f if omit is None else f.loc[f.c!=omit]
            try:
                expected=fit(q,**args)
            except StackedError:
                with pytest.raises(StackedError):p.evaluate(a,omit=omit,native=True)
                continue
            actual=p.evaluate(a,omit=omit,native=True)
            point=p.evaluate(a,omit=omit,native=False)
            for key in ['estimate','native_se','native_p']:
                assert actual[key]==pytest.approx(expected[key],abs=4e-11)
            assert point['estimate']==actual['estimate']
            assert point['native_se'] is None
            for key in ['n_obs','n_used','n_stacked','n_clusters','cohorts','dropped_cohorts','cohort_weights']:
                assert actual[key]==pytest.approx(expected[key])
            np.testing.assert_allclose(actual['event_covariance'],expected['event_covariance'],rtol=1e-9,atol=4e-11)


def test_singular_and_owned_data():
    d=sample('rcs'); args=dict(y='y',time='t',cluster='c',gvar='g',event_window=(-2,1))
    p=prepare_estimator(d,**args); b=p.evaluate()['estimate']; d.y=999
    assert p.evaluate()['estimate']==b
    d['x']=1.
    p=prepare_estimator(d,covariates=['x'],**args)
    with pytest.raises(StackedError,match='singular'):p.evaluate()


@pytest.mark.parametrize('case',['large_level','near_collinear'])
def test_numerical_reference_fallback(case):
    d=sample('rcs');xs=['x']
    if case=='large_level':d.y+=1e9
    else:
        d['x2']=d.x+1e-10*np.sin(np.arange(len(d)))
        xs.append('x2')
    args=dict(y='y',time='t',cluster='c',gvar='g',event_window=(-2,1),covariates=xs)
    p=prepare_estimator(d,**args)
    a=p.evaluate(native=True); b=fit(d,**args)
    assert a['estimate']==b['estimate']
    assert a['native_se']==b['native_se']
    for omit in [None,*p.cluster_ids]:
        raw=d if omit is None else d.loc[d.c!=omit]
        point=fit(raw,inference='point',**args)
        assert p.evaluate(omit=omit,native=False)['estimate']==point['estimate']
