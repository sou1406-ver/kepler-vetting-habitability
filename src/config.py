SEED = 42
N_SPLITS = 5
LABEL_COLUMN = "koi_disposition"
GROUP_COLUMN = "kepid"
LABELS = {"CONFIRMED": 0, "FALSE POSITIVE": 1}
FEATURE_GROUPS = {
    "G1": (
        "koi_period", "koi_duration", "koi_depth", "koi_impact", "koi_ror", "koi_model_snr",
        "koi_num_transits", "koi_max_sngle_ev", "koi_max_mult_ev",
    ),
    "G2": ("koi_steff", "koi_slogg", "koi_smet", "koi_srad", "koi_smass", "koi_kepmag"),
    "G3": ("koi_prad", "koi_teq", "koi_insol", "koi_sma", "koi_dor", "koi_srho", "koi_incl"),
    "G4": (
        "koi_fwm_stat_sig", "koi_fwm_srao", "koi_fwm_sdeco", "koi_fwm_prao", "koi_fwm_pdeco",
        "koi_dicco_msky", "koi_dikco_msky",
    ),
}
# Keys use KOI names, so both catalogs share one feature order and preprocessing.
# TOI equilibrium temperatures are omitted because their temperature-to-flux relation varies.
COMMON_FEATURES = {
    "koi_period": ("pl_orbper", "day"),
    "koi_duration": ("pl_trandurh", "hour"),
    "koi_depth": ("pl_trandep", "ppm"),
    "koi_prad": ("pl_rade", "Earth radius"),
    "koi_insol": ("pl_insol", "Earth flux"),
    "koi_steff": ("st_teff", "K"),
    "koi_slogg": ("st_logg", "log10(cm/s²)"),
    "koi_srad": ("st_rad", "solar radius"),
}
VETTING_COLUMNS = (
    LABEL_COLUMN, "koi_pdisposition", "koi_score", "koi_fpflag_nt", "koi_fpflag_ss",
    "koi_fpflag_co", "koi_fpflag_ec", "koi_disp_prov", "koi_comment", "koi_vet_stat",
    "koi_vet_date",
)
IDENTIFIER_COLUMNS = (GROUP_COLUMN, "kepoi_name", "kepler_name")
PROCESS_METADATA = (
    "koi_delivname", "koi_tce_delivname", "koi_parm_prov", "koi_sparprov", "koi_fittype",
    "koi_limbdark_mod", "koi_trans_mod", "koi_quarters", "koi_datalink_dvr", "koi_datalink_dvs",
)
COUNT_COLUMNS = ("koi_count", "koi_tce_plnt_num")
LOG1P_CANDIDATES = (
    "koi_period", "koi_duration", "koi_depth", "koi_model_snr", "koi_max_sngle_ev",
    "koi_max_mult_ev", "koi_num_transits", "koi_prad", "koi_insol", "koi_sma", "koi_dor", "koi_srho",
)
MAX_MISSING_FRACTION = 0.30
NASA_KOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    "?query=select+*+from+cumulative&format=csv"
)
