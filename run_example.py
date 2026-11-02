"""Point estimates for all four manuscript scenarios.
Run: python run_example.py
"""
#%%
from __future__ import annotations
import pandas as pd
import pymrio
import interventions as IV
from quickscan_core import (EXIO_RAW_PATH,add_aggregate_extensions_no_regex,
    build_extension_maps,build_baseline_core,FastQuickscan,logger)


def load_model():
    logger.info('Loading EXIOBASE %s',EXIO_RAW_PATH)
    exio=pymrio.parse_exiobase3(EXIO_RAW_PATH)
    exio.calc_all()  # pymrio calculates A, L and extension accounts
    add_aggregate_extensions_no_regex(exio,strict_material_used=True)
    F,FY=build_extension_maps(exio)
    Z,Y,x,A,L,S=build_baseline_core(exio,F)
    regions=Z.index.get_level_values(0).unique().tolist()
    return FastQuickscan((Z,Y,x,A,L,S,FY),IV.diet_shift_vegetarian_20(A,regions),
                         IV.transport_modal_shift_air_to_rail_10(A,regions),
                         IV.lower_beef_emissions(A,regions))


def evaluate(model,scenario,parameters=None):
    return model.evaluate(scenario,**(parameters or {}))


def main():
    model=load_model()
    rows=[]
    for scenario in ('diet','transport','beef','combined'):
        baseline,no,rb=evaluate(model,scenario)
        for k in baseline:
            rows.append(dict(intervention=scenario,extension=k,baseline=baseline[k],
                             after_no_rebound=no[k],after_rebound=rb[k],
                             pct_reduction_no_rebound=100*(1-no[k]/baseline[k]),
                             pct_reduction_rebound=100*(1-rb[k]/baseline[k])))
    df=pd.DataFrame(rows)
    df.to_csv('results_quickscan_reference.csv',index=False)
    print(df.to_string(index=False))


if __name__=='__main__': main()

# %%
