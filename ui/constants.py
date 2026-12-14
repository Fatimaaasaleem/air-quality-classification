
FEATURES = {
    "PM2.5": "Fine particles up to 2.5 micrometres across. They can reach deep into the lungs.",
    "PM10": "Inhalable particles up to 10 micrometres across, such as dust and pollen.",
    "NO2": "Nitrogen dioxide. A gas from vehicles and power plants that irritates the airways.",
    "NOx": "Combined nitrogen oxides measured together.",
    "NH3": "Ammonia. Released mainly by agriculture, livestock and waste.",
    "CO": "Carbon monoxide. A colourless gas from incomplete burning of fuel.",
    "SO2": "Sulphur dioxide. Produced by burning coal and oil.",
    "O3": "Ground-level ozone. Forms when sunlight reacts with other pollutants.",
    "Benzene": "A volatile organic compound from fuel combustion and industry.",
}

CATEGORIES = {
    "Good": (
        "#3E8E5A", "#2F7347",
        "Little or no health risk.",
        "Air quality is good. Outdoor activity is fine for everyone."
    ),
    "Satisfactory": (
        "#8DB255", "#5F8426",
        "Minor discomfort for very sensitive people.",
        "Air quality is acceptable. Unusually sensitive people may notice minor breathing discomfort."
    ),
    "Moderate": (
        "#D9A520", "#8F6A00",
        "Discomfort for people with lung or heart conditions.",
        "People with asthma or heart disease, children and older adults should limit prolonged outdoor exertion."
    ),
    "Poor": (
        "#E07B2E", "#B35A16",
        "Breathing discomfort for most people on prolonged exposure.",
        "Prolonged exposure can cause breathing discomfort for most people. Reduce time spent outdoors."
    ),
    "Very Poor": (
        "#C9482F", "#A8351F",
        "Respiratory illness likely on prolonged exposure.",
        "Prolonged exposure may cause respiratory illness. Avoid outdoor exertion."
    ),
    "Severe": (
        "#8B1E22", "#8B1E22",
        "Affects healthy people and seriously harms those with existing conditions.",
        "Air quality is hazardous. Stay indoors where possible and avoid outdoor exertion."
    ),
}

CATEGORY_ORDER = list(CATEGORIES)
CATEGORY_BY_LOWER = {name.lower(): name for name in CATEGORIES}

NEUTRAL = ("#6E8B7D", "#3F5F52", "", "")

LABEL_COLUMN = "Predicted AQI Category"
CONFIDENCE_COLUMN = "Prediction Confidence"
STATUS_COLUMN = "Prediction Status"

UNITS = {}

MODEL_SPEC = [
    ("Algorithm", "Random Forest classifier"),
    ("Estimators", "200"),
    ("Maximum depth", "10"),
    ("Minimum samples per leaf", "5"),
    ("Minimum samples split", "10"),
    ("Maximum features", "sqrt"),
    ("Class weighting", "balanced"),
    ("Random state", "42"),
]
