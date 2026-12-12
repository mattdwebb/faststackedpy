"""Weighted cell QR compression; stack eligibility and weights remain dynamic."""
import numpy as np
import pandas as pd
from .core import _setup, _point, _require


class _ReferenceRequired(Exception):
    pass


class PreparedEstimator:
    def __init__(self, data, y, time, unit=None, gvar=None, treatment=None,
                 cluster=None, covariates=None, event_window=None,
                 data_mode='auto', **options):
        d, self.lo, self.hi, self.mode, self.control, self.xs, self.covariates, _ = _setup(
            data, y, time, unit, gvar, treatment, cluster, covariates,
            event_window, data_mode, options)
        _require((d.groupby('c').g.nunique() == 1).all(),
                 'prepared assignments require homogeneous cohort within cluster')
        self.cluster_ids = tuple(d.c.unique())
        self.cohorts = d.groupby('c').g.first().reindex(self.cluster_ids).to_numpy()
        self.cohorts.setflags(write=False)
        self._raw = d.copy(deep=True)
        self._qr, self._moments, rows = [], [], []
        for (c,t), group in d.groupby(['c','t'], sort=False, observed=True):
            Z = np.column_stack([np.ones(len(group)), group[self.xs], group.y])
            A = Z * np.sqrt(group.w.to_numpy())[:,None]
            R = np.linalg.qr(A, mode='r')
            R.setflags(write=False)
            M = A.T @ A
            M.setflags(write=False)
            self._qr.append(R); self._moments.append(M)
            rows.append(dict(c=c,t=t,g=float(group.g.iloc[0]),w=float(group.w.sum()),
                             row=len(rows),n=len(group),u=0,y=0., **{x:0. for x in self.xs}))
        self._cells = pd.DataFrame(rows)

    def check_panel(self, cells, nevents):
        # Panel eligibility uses original units and observation weights, never
        # compressed cell counts. Cohorts and window membership are in cells.
        keys = pd.MultiIndex.from_frame(cells[['c','t']])
        mask = pd.MultiIndex.from_frame(self._raw[['c','t']]).isin(keys)
        d = self._raw.loc[mask]
        _require((d.groupby('u').size() == nevents).all(),
                 'UNSUPPORTED: unbalanced panel within event window; use an explicit balanced sample')
        _require((d.groupby('u').w.nunique() == 1).all(),
                 'UNSUPPORTED: panel observation weights must be time invariant within a stack')

    def regression(self, s, nonref, native):
        k = 2 + 2*len(nonref) + len(self.xs)
        blocks, rhs, transforms = [], [], []
        for row in s.itertuples():
            e = (nonref == row.e).astype(float)
            H = np.zeros((1+len(self.xs), k))
            H[0,:2+2*len(nonref)] = np.r_[1.,row.z,e,e*row.z]
            H[1:,2+2*len(nonref):] = np.eye(len(self.xs))
            factor = row.q/row.w
            R = self._qr[row.row]
            blocks.append(np.sqrt(factor)*(R[:,:-1] @ H))
            rhs.append(np.sqrt(factor)*R[:,-1])
            transforms.append((row.row,row.c,factor,H))
        A, b = np.vstack(blocks), np.concatenate(rhs)
        n = int(s.n.sum())
        beta, _, rank, singular = np.linalg.lstsq(A,b,rcond=np.finfo(float).eps*max(n,k))
        if len(singular) < k or singular[-1] <= 1e-8*singular[0]:
            raise _ReferenceRequired()
        _require(rank == k, 'IDENTIFICATION_FAILURE: singular regression design')
        if np.linalg.norm(A@beta) > 1e6*max(np.linalg.norm(b-A@beta),np.finfo(float).tiny):
            raise _ReferenceRequired()
        clusters = list(s.c.unique()); G = len(clusters); V = None
        if native:
            _require(n > k, 'IDENTIFICATION_FAILURE: no residual degrees of freedom')
            _require(G >= 2, 'IDENTIFICATION_FAILURE: at least two original clusters required')
            scores = {c: np.zeros(k) for c in clusters}
            for index,c,factor,H in transforms:
                M = self._moments[index]
                scores[c] += factor * H.T @ (M[:-1,-1] - M[:-1,:-1] @ H @ beta)
            score = np.stack(list(scores.values()))
            bread = np.linalg.inv(A.T @ A)
            V = bread @ (score.T @ score) @ bread * G/(G-1)*(n-1)/(n-k)
            V = (V+V.T)/2
        return beta,V,n,k,G

    def evaluate(self, cohorts=None, omit=None, native=False):
        a = self.cohorts if cohorts is None else np.asarray(cohorts,float)
        _require(a.shape == self.cohorts.shape,'assignment length differs from prepared clusters')
        a = np.where(np.isnan(a) | (a == 0),np.inf,a)
        _require((np.isposinf(a) | (np.isfinite(a) & (a == np.floor(a)))).all(), 'invalid cohort dates')
        _require(omit is None or omit in self.cluster_ids, 'unknown deleted cluster')
        d = self._cells.assign(g=self._cells.c.map(dict(zip(self.cluster_ids,a))))
        if omit is not None:
            d = d.loc[d.c != omit]
        try:
            r = _point(d,self.lo,self.hi,self.mode,self.control,self.xs,native=native,compiled=self)
        except _ReferenceRequired:
            raw=self._raw.assign(g=self._raw.c.map(dict(zip(self.cluster_ids,a))))
            if omit is not None:raw=raw.loc[raw.c!=omit]
            r=_point(raw,self.lo,self.hi,self.mode,self.control,self.xs,native=native)
        # These internal rows describe compressed cells rather than people.
        r.pop('stack',None)
        r['events'] = r['event_study']
        r['metadata']['covariates_requested'] = self.covariates
        r['metadata']['covariates_used'] = self.covariates
        return r


def prepare_estimator(*args, **kwargs):
    return PreparedEstimator(*args, **kwargs)
