"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import colour, clock, cover, contours, detector_calibration, lifetime, lineaments, native_check, optical_quality, quality, readout, receipts, registration, render, scale, visits, texture, transects
from .frame import report_source
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str
    scan_groups: int = 0

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit, "scan_groups": self.scan_groups,
        }

    def capture_ids(self, records):
        sources = sequence(records, "Selected captures", self.minimum, self.maximum)
        ids = [record_id(value, "capture") for value in sources]
        if len(set(ids)) != len(ids):
            raise InputError("Choose different captures for this comparison.")
        return ids


COORDINATE = {"x":62,"y":34}
COUNT = {"dark_rate_counts_per_ns":6,"minimum_total_counts":35}
AREA = {"left_px":10,"right_px":247,"top_px":24,"bottom_px":60}


TOOLS = OrderedDict([
    ("gate-card", Operation("Read the original exposure gate card", "Native acquisitions",1,1,"none",
                            clock.inspect_clock,{},"selection","native photon units")),
    ("gate-support", Operation("Audit original photon gates and native coverage", "Native acquisitions",3,visits.MAX_EXPOSURES,"none",
                               visits.clinic_support,{},"gaps","recorded gates",1)),
    ("native-decay", Operation("Read the native photon decay trace", "Native acquisitions",3,visits.MAX_EXPOSURES,"point",
                               visits.native_trace,COORDINATE,"selection","photon counts",1)),
    ("dark-field", Operation("Measure the separate dark-field background rate", "Native acquisitions",3,visits.MAX_EXPOSURES,"point",
                              visits.background,COORDINATE,None,"counts / ns",1)),
    ("apparent-lifetime", Operation("Map the native single-decay lifetime", "Lifetime and components",4,visits.MAX_EXPOSURES,"point",
                                    lifetime.apparent_lifetime,COORDINATE|COUNT|AREA|{"fit_start_ns":1.5},
                                    None,"ns",1)),
    ("response-calibration", Operation("Calibrate an impulse response and test a held-out film", "Lifetime and components",8,2*visits.MAX_EXPOSURES,"none",
                                       lifetime.response_calibration,COORDINATE|COUNT|{"impulse_x":60,"impulse_y":34,
                                       "check_x":183,"check_y":35,"known_holdout_lifetime_ns":3.22,"holdout_tolerance_ns":.22,
                                       "fit_start_ns":0}, "selection","ns",2)),
    ("component-fractions", Operation("Map two observed lifetime components", "Lifetime and components",4,visits.MAX_EXPOSURES,"point",
                                      lifetime.mixture,COORDINATE|AREA|COUNT|{"first_lifetime_ns":.82,
                                      "second_lifetime_ns":3.22,"maximum_fit_residual":.2,"fit_start_ns":0},
                                      None,"fraction",1)),
    ("first-photon", Operation("Correct first-photon pile-up from observed resets", "Counting and timing",4,visits.MAX_EXPOSURES,"point",
                               readout.first_arrival,COORDINATE,"gaps","photons / reset",1)),
    ("cadence-witness", Operation("Compare independently recorded excitation periods", "Counting and timing",8,2*visits.MAX_EXPOSURES,"point",
                                  readout.cadence_compare,COORDINATE|COUNT|{"maximum_emission_delay_ns":37,"timing_tolerance_ns":.34,
                                  "minimum_peak_rate_ns":35},"selection","ns",2)),
    ("independent-lifetime", Operation("Check a lifetime in an independent visit", "Counting and timing",8,2*visits.MAX_EXPOSURES,"point",
                                        lifetime.lifetime_repeat,COORDINATE|COUNT|{"maximum_lifetime_change_ns":.18,"fit_start_ns":1.5},
                                        "selection","ns",2)),
    ("native-phasor", Operation("Inspect native photon phase coordinates", "Lifetime and components",4,visits.MAX_EXPOSURES,"point",
                                readout.lifetime_phasor,COORDINATE|COUNT|{"harmonic":1},None,"ns",1)),
    ("raw-count-range", Operation("Inspect unsigned count range and native saturation", "Native detector quality",1,1,"none",
                                   detector_calibration.counting_range,{"min_count_dn":5,"max_count_dn":62000},"clipping","native counts")),
    ("repeat-transfer", Operation("Recheck detector transfer at the same physical irradiations", "Native detector quality",8,2*visits.MAX_EXPOSURES,"point",
                                   detector_calibration.repeated_transfer,COORDINATE|{"maximum_relative_gain_change":.10},
                                   "uncertain","relative gain",2)),
    ("detector-responsivity", Operation("Check native count gain against separate irradiations", "Native detector quality",4,visits.MAX_EXPOSURES,"none",
                                        detector_calibration.responsivity,COORDINATE|{"max_holdout_residual_counts":65,"min_check_share":.80},
                                        "uncertain","counts / monitor DN",1)),
    ("detector-dark-structure", Operation("Map persistent dark count and row departures", "Native detector quality",3,visits.MAX_EXPOSURES,"point",
                                          detector_calibration.dark_structure,COORDINATE,"warm","counts / ns",1)),
    ("independent-photodiode", Operation("Inspect independent light levels beside native counts", "Native detector quality",4,visits.MAX_EXPOSURES,"none",
                                        detector_calibration.compare_photodiode,{"left_px":10,"right_px":247},
                                        None,"native counts",1)),
    ("absolute-clock-audit", Operation("Audit independent absolute trigger receipts", "Native acquisitions",3,visits.MAX_EXPOSURES,"none",
                                       receipts.audit_receipts,{},"selection","ns",1)),
    ("transect", Operation("Native count transect", "Detector geometry", 1, 1, "line", transects.transect,
                          {"spacing_mm": .012, "half_width_mm": .024, "count_threshold": 500, "min_change": 30}, "edge", "native counts")),
    ("boundary-compare", Operation("Compare native count transects", "Detector geometry", 2, 2, "line", transects.boundary_difference,
                               {"second_shift_x":0,"second_shift_y":0,"count_threshold":500,"half_width_mm":.024}, None, "native counts")),
    ("support", Operation("Original acquisition coverage gaps", "Detector geometry", 1, 1, "polygon", cover.survey_gap,
                         {"reliable_margin_mm":.12}, "gaps", "mm")),
    ("exposure", Operation("Detector illumination field consistency", "Native detector quality", 1, 1, "polygon", colour.exposure_falloff,
                          {"radius":12,"limit":.18}, "shade", "relative luma")),
    ("tone", Operation("Inspect detector count display limits", "Native detector quality", 1, 1, "none", render.histogram_review,
                      {"palette":"relief","low":.06,"high":.55}, None, "linear detector counts / 4096")),
    ("registration", Operation("Repeat scan registration", "Repeat examination", 2, 2, "none", registration.registration_report,
                               {"model":"translation","shift_x":0,"shift_y":0}, None, "linear detector counts / 4096")),
    ("light-compare", Operation("Compare registered native count planes", "Repeat examination", 2, 2, "polygon", registration.paired_light,
                               {"model":"translation","shift_x":0,"shift_y":0,"delta_light":.12}, "selection", "linear detector counts / 4096 difference")),
    ("overlay", Operation("Overlay registered detector frames", "Repeat examination", 2, 2, "none", registration.overlay_payload,
                         {"shift_x":0,"shift_y":0,"weight":.5}, None, "linear detector counts / 4096")),
    ("texture", Operation("Detector pattern roughness", "Detector structure", 1, 1, "polygon", texture.surface_roughness,
                         {"radius":2.4,"rough_limit":.04}, "ripple", "local luma departure")),
    ("direction", Operation("Native detector feature direction", "Detector structure", 1, 1, "polygon", texture.surface_direction,
                           {"confidence":.61,"radius":4.5}, "ripple", "degrees")),
    ("spectrum", Operation("Native detector pattern spacing", "Detector structure", 1, 1, "polygon", texture.ripple_spectrum,
                          {"minimum_cycle_pixels":4,"maximum_cycle_pixels":50}, "selection", "linear detector counts / 4096")),
    ("edge-density", Operation("Native detector edge density", "Detector structure", 1, 1, "polygon", texture.edge_density,
                              {"radius":2.5,"threshold":.07}, "edge", "local luma gradient")),
    ("scale", Operation("Measured board-scale cross-check", "Scale", 1, 1, "none", scale.scale_crosscheck,
                       {"min_coverage":.88,"relative_tolerance":.055}, "path", "linear detector counts / 4096")),
    ("known-area", Operation("Known-area calibration check", "Scale", 1, 1, "polygon", scale.polygon_scale,
                            {"reference_area_mm2":.55,"minimum_coverage":.75}, "selection", "linear detector counts / 4096")),
    ("distance", Operation("Measured plate distance", "Scale", 1, 1, "line", scale.distance_read,
                          {"spacing_mm":.012}, None, "linear detector counts / 4096")),
    ("edges", Operation("Connected image edges", "Detector structure", 1, 1, "polygon", lineaments.measured_edge_network,
                        {"strong_edge":.082,"near_edge":.026,"smoothing":1.2}, "edge", "luma gradient")),
    ("landmarks", Operation("Plate landmark density", "Detector structure", 1, 1, "polygon", lineaments.survey_distinctness,
                            {"footprint_px":9,"strong":.05}, "selection", "gradient interaction")),
    ("flatness", Operation("Flat target consistency", "Native detector quality", 1, 1, "polygon", quality.flatness_grid,
                          {"cell_px":24,"maximum_deviation":.09}, "uncertain", "linear detector counts / 4096")),
    ("focus", Operation("Optical focus field", "Native detector quality", 1, 1, "polygon", quality.focus_grid,
                       {"cell_px":32,"minimum_structure":.025}, "uncertain", "relative support")),
    ("edge-resolution", Operation("Measure detector edge spread", "Native detector quality", 1, 1, "pair", optical_quality.inspect_edge,
                                  {"half_width_px":6.5,"minimum_contrast":.10}, "selection", "linear detector counts / 4096")),
    ("symmetry", Operation("Opposite-side contrast", "Native detector quality", 1, 1, "polygon", quality.symmetry_check,
                           {"delta_light":.065}, "uncertain", "linear detector counts / 4096")),
    ("contours", Operation("Detector count contours", "Detector structure", 1, 1, "polygon", contours.draw_contours,
                           {"smoothing":.85}, "path", "linear detector counts / 4096")),
    ("transport", Operation("Verify lossless 16-bit detector transport", "Native detector quality", 1, 1, "none", native_check.transport,
                           {"delta_limit":.05}, "unusual", "native counts")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = tool.capture_ids(capture_ids)
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    if sum(image.width*image.height for image in handles)>visits.MAX_WORKING_ORIGINAL_PIXELS:
        raise InputError("Too many native detector pixels for one photon measurement. Use a smaller original batch or raster.")
    frames = [visits.with_original(store, handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    if tool.maximum > 2:
        report, arrays = tool.handler(frames, options)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report.setdefault("title", tool.title)
    eligibility = report.get("eligibility")
    if eligibility and not eligibility["eligible"]:
        report["decision"] = {"usable": False, "reason": "The saved original evidence does not meet this operation’s measurement requirements."}
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [report_source(handle.id, handle.measurement) for handle in handles]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
