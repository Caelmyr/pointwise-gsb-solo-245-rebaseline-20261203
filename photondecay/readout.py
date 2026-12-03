"""Quantify first-arrival suppression, true excitation cadence and native phase moments."""

import numpy as np

from .lifetime import dark_level, net_counts
from .values import InputError, finite_list, integer, rounded, value_range
from .visits import Sweep, split_visits


def first_arrival(frames,options):
    sweep=Sweep.read(frames)
    stamps=[exposure.clock for exposure in sweep.frames]
    trials={mark.resets for mark in stamps}
    if len(trials)!=1 or stamps[0].role!=5 or not sweep.complete_cycle():
        raise InputError("Choose a complete first-photon visit with a common, recorded reset count and contiguous original gates from time zero.")
    resets=trials.pop()
    x,y=sweep.coordinate(options)
    remaining=resets-(np.cumsum(sweep.counts,axis=0)-sweep.counts)
    eligible=sweep.supported.all(axis=0)&np.all(remaining>sweep.counts,axis=0)
    bound=np.divide(sweep.counts,remaining,out=np.zeros_like(sweep.counts),where=eligible[None,:,:])
    corrected=np.where(eligible[None,:,:],-np.log1p(-bound),np.nan)
    summed=np.sum(corrected,axis=0)
    observed=sweep.counts[:,y,x]
    result=corrected[:,y,x]
    records=[]
    for row,k in zip(sweep.row(x,y),range(len(stamps)),strict=True):
        usable=bool(eligible[y,x])
        records.append(row|{"trial_survivors":int(remaining[k,y,x]) if usable else None,
                            "first_photon_probability":rounded(observed[k]/resets,7) if usable else None,
                            "estimated_arrivals_per_reset":rounded(result[k],7)})
    chart={"axis":finite_list(sweep.midpoints,6),"amplitude":finite_list(result,7),
           "reference_amplitude":finite_list(observed/resets,7),"reference_label":"Observed first-photon probability",
           "axis_label":"Gate centre after reset (ns)","value_label":"Photons per reset"}
    return {"statistics":{"source_xy":sweep.native_xy(x,y),"recorded_trials_per_gate":resets,
                          "registered_first_photon_counts":int(observed.sum()) if sweep.supported[:,y,x].all() else None,
                          "corrected_photons_per_trial":rounded(summed[y,x],7),
                          "raw_photons_per_trial":rounded(observed.sum()/resets,7) if eligible[y,x] else None,
                          "native_sites_corrected":int(eligible.sum()),"sites_with_unresolved_survivors":int((~eligible).sum())},
            "first_arrival_history":records,"photon_trace":chart,
            "eligibility":{"eligible":bool(eligible[y,x])},
            "legend":"Each supported bin uses the actual number of detector resets that have not already recorded an earlier photon."}, \
           {"main":sweep.original(summed,np.nan),"support":sweep.original(eligible,False),
            "gaps":sweep.original(~eligible,False)}


def observed_peak(sweep,x,y,options):
    if not sweep.complete_cycle() or not sweep.supported[:,y,x].all():
        raise InputError("The native timing witness needs a complete cycle at the selected detector position.")
    actual=np.maximum(net_counts(sweep,options)[:,y,x],0)/sweep.widths
    peak=int(np.argmax(actual))
    floor=value_range(options.get("minimum_peak_rate_ns",35),"Smallest reportable peak rate per nanosecond",1,30000)
    if actual[peak]<floor:
        raise InputError("The native count rates do not contain a qualifying timing peak.")
    return {"visit":sweep.visit,"original_period_ns":sweep.period,
            "peak_gate_bounds_ns":[float(sweep.first[peak]),float(sweep.stop[peak])],
            "peak_phase_ns":float(sweep.midpoints[peak]),"observed_count_rate":rounded(actual[peak],6),
            "original_gate":sweep.row(x,y)[peak]}


def possible_onsets(peak,limit):
    phase=peak["peak_phase_ns"]
    period=peak["original_period_ns"]
    return [float(index*period+phase) for index in range(1+int(limit/period)) if index*period+phase<=limit]


def modulo_distance(true_onset,peak):
    period=peak["original_period_ns"]
    phase=peak["peak_phase_ns"]
    return abs((true_onset-phase+period/2)%period-period/2)


def cadence_compare(frames,options):
    first,second=split_visits(frames)
    if first.period==second.period:
        raise InputError("Choose two independent whole-cycle observations with different physically recorded periods.")
    if any(sweep.frames[0].clock.role!=6 for sweep in (first,second)):
        raise InputError("Both timing originals must be designated as cadence observations on their recorded tags.")
    x,y=first.coordinate(options)
    a,b=[observed_peak(visit,x,y,options) for visit in (first,second)]
    stop=value_range(options.get("maximum_emission_delay_ns",37),"Largest physically considered emission delay",2,200)
    tolerance=value_range(options.get("timing_tolerance_ns",.34),"Accepted time-match deviation",.025,4)
    candidates=[]
    for time in possible_onsets(a,stop):
        error=modulo_distance(time,b)
        candidates.append({"true_onset_candidate_ns":time,
                           "whole_cycles_after_first_trigger":int(time/a["original_period_ns"]),
                           "separate_repeat_residual_ns":rounded(error,7),"compatible":error<=tolerance})
    permitted=[choice["true_onset_candidate_ns"] for choice in candidates if choice["compatible"]]
    statistic={"first_period_ns":first.period,"independent_period_ns":second.period,
               "observed_first_peak_phase_ns":a["peak_phase_ns"],"observed_repeat_peak_phase_ns":b["peak_phase_ns"],
               "jointly_supported_onsets_ns":permitted,"unique_supported_onset":len(permitted)==1}
    return {"statistics":statistic,"candidate_onsets":candidates,"actual_gate_peaks":[a,b],
            "eligibility":{"eligible":bool(permitted)},
            "legend":"Physical delay candidates must explain the native peak positions in both independently recorded excitation periods."},first.base(x,y)


def complex_gate(start,stop,period,harmonic):
    frequency=2*np.pi*harmonic/period
    return (np.exp(1j*frequency*stop)-np.exp(1j*frequency*start))/(1j*frequency*(stop-start))


def lifetime_phasor(frames,options):
    sweep=Sweep.read(frames)
    if not sweep.complete_cycle():
        raise InputError("A native phasor is computed only from a complete physical excitation cycle.")
    harmonic=integer(options.get("harmonic",1),"Excitation harmonic",1,5)
    source=np.maximum(net_counts(sweep,options),0)
    total=source.sum(axis=0)
    minimum=value_range(options.get("minimum_total_counts",55),"Minimum net photons for a phasor",1,200000)
    good=sweep.supported.all(axis=0)&(total>=minimum)
    basis=complex_gate(sweep.first,sweep.stop,sweep.period,harmonic)
    complex_sum=np.einsum("i,ijk->jk",basis,source)
    normalized=np.divide(complex_sum,total,out=np.full_like(complex_sum,np.nan),where=good)
    x,y=sweep.coordinate(options)
    g,s=normalized.real,normalized.imag
    angle=np.arctan2(s,g)
    phase=np.tan(angle)*sweep.period/(2*np.pi*harmonic)
    usable=good & (g>0) & (s>=0)
    phase=np.where(usable,phase,np.nan)
    return {"statistics":{"native_xy":sweep.native_xy(x,y),"harmonic":harmonic,
                          "cosine_g":rounded(g[y,x],7),"sine_s":rounded(s[y,x],7),
                          "phase_lifetime_ns":rounded(phase[y,x],7),"qualified_sites":int(usable.sum())},
            "eligibility":{"eligible":bool(usable[y,x])},
            "phase_coordinate_note":"The normalized circle moment is integrated across actual gate widths.",
            "legend":"Native full-cycle phase moments give a phase lifetime with explicit eligibility. A mixture can have the same apparent lifetime."}, \
           {"main":sweep.original(phase,np.nan),"support":sweep.original(usable,False),
            "phasor_g":sweep.original(g,np.nan),"phasor_s":sweep.original(s,np.nan)}
