"""EXIOBASE Quickscan: pymrio baseline, exact low-rank counterfactual multipliers.

With fixed x, A'=A+U E_J.T. Woodbury yields
 S (I-A')^-1 = M + (M U) (I-E_J.T L U)^-1 E_J.T L.
This calculates the same result as a full updated inverse (up to rounding).
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
import pymrio

logger = logging.getLogger('quickscan')
logging.basicConfig(level=logging.INFO)
EXIO_RAW_PATH = '../EXIOBASE_v_3_9_6/IOT_2021_pxp.zip'
EU_REGIONS = ['AT','BE','BG','CY','CZ','DE','DK','EE','ES','FI','FR','GR','HR','HU','IE','IT','LT','LU','LV','MT','NL','PL','PT','RO','SE','SI','SK']
HH = 'Final consumption expenditure by households'
REGION_GROUPS = {'EU': EU_REGIONS}


def _series_sum(df):
    return df.apply(pd.to_numeric,errors='coerce').fillna(0).sum(axis=0)


def _ghg(F, include_hfc_pfc=False):
    gwp = {'co2':1., 'ch4':27.9, 'n2o':273., 'sf6':24300.}
    if include_hfc_pfc:
        gwp.update({'hfc':1430., 'pfc':7390.})
    total = pd.Series(0., index=F.columns)
    for label, row in F.iterrows():
        tokens = str(label).lower().replace('-',' ').replace('_',' ').split()
        if 'co2' in tokens and ('bio' in tokens or 'biogenic' in tokens):
            continue
        for key, factor in gwp.items():
            if key in tokens:
                total = total.add(pd.to_numeric(row,errors='coerce').fillna(0)*factor,fill_value=0)
                break
    return total


def add_aggregate_extensions_no_regex(exio, strict_material_used=True, include_hfc_pfc=False):
    for name, ext, fun in [
        ('GHG - total',exio.air_emissions,lambda f:_ghg(f,include_hfc_pfc)),
        ('Land use - total',exio.land,_series_sum),
        ('Water consumption blue - total',exio.water,lambda f:_series_sum(f.loc[[str(i).lower().startswith('water consumption blue') for i in f.index]])),
        ('Material use - total',exio.material,lambda f:_series_sum(f.loc[f.index.to_series().str.contains('used',case=False,regex=False)&~f.index.to_series().str.contains('unused',case=False,regex=False)]) if strict_material_used else _series_sum(f)),
    ]:
        for field in ('F','F_Y'):
            table = getattr(ext,field)
            table.loc[name] = fun(table.drop(index=[name],errors='ignore'))


def build_extension_maps(exio):
    names={'GHG':(exio.air_emissions,'GHG - total'),'Land':(exio.land,'Land use - total'),
           'Water':(exio.water,'Water consumption blue - total'),'Material':(exio.material,'Material use - total')}
    return ({k:obj.F.loc[[row]] for k,(obj,row) in names.items()},
            {k:obj.F_Y.loc[[row]] for k,(obj,row) in names.items()})


def build_baseline_core(exio, F_map):
    Z,Y,x,A,L = exio.Z, exio.Y, exio.x, exio.A, exio.L
    S={k:pymrio.calc_S(F,x) for k,F in F_map.items()}
    return Z,Y,x,A,L,S


@dataclass
class Intervention:
    region_prod: List[str]
    region_cons: List[str]
    Reduction_A: float
    Reduction_S: float
    Reduction_Y: float
    shift_deflation: float
    products_reduce: np.ndarray
    products_increase: np.ndarray
    sectors_target_AS: np.ndarray
    name: str
    description: str
    REBOUND: bool = True
    rebound_share: float = 1.
    penetration: float = 1.
    change_Z: bool = False
    change_S: bool = False


def make_products_mask(A,names):
    canonical=A.index.get_level_values(1)[:200]
    return np.array([any(term.lower() in str(sector).lower() for term in names) for sector in canonical],dtype=bool)


def sector_indices(idx, mask, regions=None):
    reg=np.asarray(idx.get_level_values(0))
    sec=np.asarray(idx.get_level_values(1))
    first=reg[0]
    canonical=sec[reg==first][:200]
    selected=set(canonical[mask])
    present=np.isin(sec,list(selected))
    if regions is not None:
        present &= np.isin(reg,regions)
    return np.flatnonzero(present)


def _weights(base):
    total=base.sum()
    return base/total if total>0 else np.full(len(base),1./len(base))


class VectorTransform:
    """Y/Z column: saved amounts redistributed to substitutes then untargeted rows.
    theta=0 gives no rebound; theta=1 gives full residual rebound.
    """
    def __init__(self, base, red, inc, delta):
        self.base=np.asarray(base,dtype=float)
        self.red=np.asarray(red,dtype=int)
        self.inc=np.setdiff1d(np.asarray(inc,dtype=int),self.red)
        self.rest=np.setdiff1d(np.arange(len(self.base)),np.union1d(self.red,self.inc))
        self.delta=float(delta)
        if not (0<=self.delta<=1): raise ValueError('Invalid substitution share')
        if self.delta>0 and not len(self.inc): raise ValueError('Missing substitution sectors')
        self.saved_base=float(self.base[self.red].sum())
        self.winc=_weights(self.base[self.inc]) if len(self.inc) else np.array([])
        self.wrest=_weights(self.base[self.rest]) if len(self.rest) else np.array([])
    def delta_vector(self, magnitude,theta):
        magnitude=float(magnitude)
        theta=float(theta)
        if not 0<=magnitude<=1 or not 0<=theta<=1: raise ValueError('Invalid draw')
        d=np.zeros_like(self.base)
        d[self.red]=-magnitude*self.base[self.red]
        saved=magnitude*self.saved_base
        if len(self.inc): d[self.inc]+=self.delta*saved*self.winc
        if len(self.rest): d[self.rest]+=theta*(1-self.delta)*saved*self.wrest
        return d


class FastQuickscan:
    """Precompute pymrio MRIO baseline, S*L and Woodbury basis for hospitality Z.

    J contains affected production columns. All interventions only alter columns J.
    For EU aggregate results, each run costs O(n*r + r^3) rather than O(n^3).
    """
    def __init__(self, model, diet,transport,beef):
        Z,Y,x,A,L,S,FY=model
        self.keys=list(S)
        self.Y=Y
        self.n=len(A)
        self.eu_cols=[Y.columns.get_loc((r,HH)) for r in EU_REGIONS if (r,HH) in Y.columns]
        self.y0=Y.iloc[:,self.eu_cols].to_numpy(dtype=float).sum(axis=1)
        self.direct=np.array([sum(float(FY[k].loc[:,(r,HH)].iloc[0]) for r in EU_REGIONS if (r,HH) in FY[k].columns) for k in self.keys])
        self.S=np.vstack([S[k].to_numpy().reshape(-1) for k in self.keys])
        self.L=L.to_numpy(dtype=float)
        # pymrio.calc_M once for all four extensions; no repeated MRIO inverses.
        stacked=pd.DataFrame(self.S,index=self.keys,columns=A.columns)
        self.M=pymrio.calc_M(stacked,L).to_numpy(dtype=float)
        self.baseline=self.M @ self.y0+self.direct
        self.diet=diet; self.transport=transport; self.beef=beef
        self.dietY=[];self.transportY=[]
        for reg in EU_REGIONS:
            col=(reg,HH)
            if col in Y.columns:
                base=Y[col].to_numpy(dtype=float)
                self.dietY.append(VectorTransform(base,sector_indices(Y.index,diet.products_reduce),sector_indices(Y.index,diet.products_increase),diet.shift_deflation))
                self.transportY.append(VectorTransform(base,sector_indices(Y.index,transport.products_reduce),sector_indices(Y.index,transport.products_increase),transport.shift_deflation))
        # Aggregate all EU household response basis vectors ONCE.
        # Each MC run then uses only vector additions, no 27-country loops.
        self.diet_d0=np.zeros(self.n)
        self.diet_d1=np.zeros(self.n)
        self.transport_d0=np.zeros(self.n)
        self.transport_d1=np.zeros(self.n)
        self.combined_rebound_diet=np.zeros(self.n)
        self.combined_rebound_transport=np.zeros(self.n)
        for td,tt in zip(self.dietY,self.transportY):
            self.diet_d0+=td.delta_vector(1.,0.)
            self.diet_d1+=td.delta_vector(1.,1.)-td.delta_vector(1.,0.)
            self.transport_d0+=tt.delta_vector(1.,0.)
            self.transport_d1+=tt.delta_vector(1.,1.)-tt.delta_vector(1.,0.)
            excluded=np.union1d(np.union1d(td.red,td.inc),np.union1d(tt.red,tt.inc))
            rest=np.setdiff1d(np.arange(self.n),excluded)
            if len(rest):
                w=_weights(td.base[rest])
                self.combined_rebound_diet[rest]+=(1-td.delta)*td.saved_base*w
                self.combined_rebound_transport[rest]+=(1-tt.delta)*tt.saved_base*w
        self.J=sector_indices(Z.columns,diet.sectors_target_AS,EU_REGIONS)
        if not len(self.J):raise ValueError('No hospitality columns selected')
        inv_x=np.asarray(x).reshape(-1)[self.J]
        if np.any(inv_x==0):raise ValueError('Zero baseline output in target hospitality columns')
        red=sector_indices(Z.index,diet.products_reduce)
        inc=sector_indices(Z.index,diet.products_increase)
        # Fixed basis for complete diet reduction (p=1, Reduction_Y=0):
        # U(theta, p) = p*(1-Reduction_Y) * (U0 + theta*Urebound)
        self.U0=np.empty((self.n,len(self.J)),dtype=float)
        self.U1=np.empty_like(self.U0)
        for c,j in enumerate(self.J):
            t=VectorTransform(Z.iloc[:,j].to_numpy(dtype=float),red,inc,diet.shift_deflation)
            d0=t.delta_vector(1.,0.)
            d1=t.delta_vector(1.,1.)
            self.U0[:,c]=d0/inv_x[c]
            self.U1[:,c]=(d1-d0)/inv_x[c]
        self.LJ=self.L[self.J,:]
        self.K0=self.LJ @ self.U0
        self.K1=self.LJ @ self.U1
        self.H0=self.M @ self.U0
        self.H1=self.M @ self.U1
        # S-only sector multiplier reduction: global GHG sectors as original code.
        beef_cols=sector_indices(A.columns,beef.products_reduce)
        self.beef_row=self.keys.index('GHG')
        s_beef=np.zeros(self.n)
        s_beef[beef_cols]=self.S[self.beef_row,beef_cols]
        self.beefM=s_beef @ self.L
        self.beefH0=self.beefM @ self.U0
        self.beefH1=self.beefM @ self.U1
        logger.info('Model: %s products x %s; %s EU household columns; %s changed hospitality columns; %s extensions',self.n,self.n,len(self.eu_cols),len(self.J),len(self.keys))

    def demand(self, scenario, penetration, transport_Ry, theta):
        y=self.y0.copy()
        d=penetration*(1-self.diet.Reduction_Y)
        t=(penetration if scenario=='combined' else 1.)*(1-transport_Ry)
        if scenario in ('diet','combined'):
            y+=d*self.diet_d0
        if scenario in ('transport','combined'):
            y+=t*self.transport_d0
        if theta:
            if scenario=='combined':
                y+=theta*(d*self.combined_rebound_diet+t*self.combined_rebound_transport)
            elif scenario=='diet':
                y+=theta*d*self.diet_d1
            elif scenario=='transport':
                y+=theta*t*self.transport_d1
        return y

    def footprint(self,scenario,penetration=1.,rebound_share=1.,transport_Ry=.8,beef_Rs=.65,rebound=True):
        theta=float(rebound_share if rebound else 0.)
        y=self.demand(scenario,penetration,transport_Ry,theta)
        beef_factor=(1.-beef_Rs) if scenario in ('beef','combined') else 0.
        values=self.M @ y + self.direct
        if beef_factor:
            values[self.beef_row]-=beef_factor*(self.beefM@y)
        if scenario in ('diet','combined'):
            mag=penetration*(1-self.diet.Reduction_Y)
            K=mag*(self.K0+theta*self.K1)
            rhs=self.LJ @ y
            correction=np.linalg.solve(np.eye(len(self.J))-K,rhs)
            H=mag*(self.H0+theta*self.H1)
            values+=H @ correction
            if beef_factor:
                values[self.beef_row]-=beef_factor*(mag*(self.beefH0+theta*self.beefH1)@correction)
        return dict(zip(self.keys,map(float,values)))

    def evaluate(self,scenario,**parameters):
        defaults=dict(penetration=1.,rebound_share=1.,transport_Ry=.8,beef_Rs=.65)
        defaults.update(parameters)
        no=self.footprint(scenario,**defaults,rebound=False)
        rb=self.footprint(scenario,**defaults,rebound=True)
        return dict(zip(self.keys,map(float,self.baseline))),no,rb
