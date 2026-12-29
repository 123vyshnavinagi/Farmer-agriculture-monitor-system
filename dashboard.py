import base64
import rasterio
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
import folium
from streamlit_folium import st_folium
import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="FarmerFirst",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Language choice (English / Telugu)
language = st.sidebar.radio(
    "Language / భాష", ["English", "తెలుగు"], horizontal=True, key="language"
)
telugu = language == "తెలుగు"

# Telugu translations: a Telugu speaker can correct the wording here
TELUGU = {
    'VEGETATION HEALTH SYSTEM':
        'పంట పచ్చదనం పర్యవేక్షణ వ్యవస్థ',
    'AI-Powered Vegetation Health and Drought Monitoring':
        'AI సహాయంతో పచ్చదనం మరియు కరవు పర్యవేక్షణ',
    'Welcome to FarmerFirst — a satellite-based environmental monitoring prototype for Aspari Mandal.':
        'ఫార్మర్\u200cఫస్ట్\u200cకు స్వాగతం — ఆస్పరి మండలం కోసం ఉపగ్రహ ఆధారిత పర్యావరణ పర్యవేక్షణ నమూనా.',
    'Dashboard setup started successfully!':
        'డాష్\u200cబోర్డ్ విజయవంతంగా ప్రారంభమైంది!',
    'Select Analysis Year':
        'విశ్లేషణ సంవత్సరం',
    'Choose a year':
        'సంవత్సరాన్ని ఎంచుకోండి',
    'Please open the list below and select a year!':
        'కింద ఉన్న జాబితా తెరిచి ఒక సంవత్సరాన్ని ఎంచుకోండి!',
    'You are viewing {}.':
        'మీరు {} సంవత్సరాన్ని చూస్తున్నారు.',
    '👨\u200d🌾 For Farmers':
        '👨\u200d🌾 రైతుల కోసం',
    'Overview':
        'సారాంశం',
    'Trends':
        'మార్పులు',
    'Map (2025)':
        'పటం (2025)',
    'About':
        'వివరాలు',
    'ML Prediction':
        'ML అంచనా',
    '👨\u200d🌾 Check the crop greenness':
        '👨\u200d🌾 పంట పచ్చదనం చూడండి',
    'Choose a location number':
        'స్థలం నంబర్ ఎంచుకోండి',
    'Choose a 2025 period':
        '2025లో ఒక కాలాన్ని ఎంచుకోండి',
    '🟤 Very little green cover expected. Please check the field.':
        '🟤 పచ్చదనం చాలా తక్కువగా ఉంటుందని అంచనా. దయచేసి పొలాన్ని పరిశీలించండి.',
    '🟡 Low to moderate green cover expected. Keep watching the field.':
        '🟡 పచ్చదనం తక్కువ నుండి మధ్యస్థంగా ఉంటుందని అంచనా. పొలాన్ని గమనిస్తూ ఉండండి.',
    '🟢 Good green cover expected.':
        '🟢 పచ్చదనం బాగా ఉంటుందని అంచనా.',
    'Model predicted (NDVI)':
        'మోడల్ అంచనా (NDVI)',
    'Satellite measured (NDVI)':
        'ఉపగ్రహం కొలిచినది (NDVI)',
    'For this record, the prediction was off by **{:.2f}**.':
        'ఈ రికార్డులో అంచనాకు, కొలతకు తేడా **{:.2f}**.',
    "These are past 2025 results, not today's condition. Green cover alone does not show crop disease or water need.":
        'ఇవి 2025 నాటి పాత ఫలితాలు, నేటి పరిస్థితి కాదు. పచ్చదనం మాత్రమే చూసి పంట తెగులు లేదా నీటి అవసరం చెప్పలేము.',
    '📅 How was {} compared with another year?':
        '📅 మరో సంవత్సరంతో పోలిస్తే {} ఎలా ఉంది?',
    'Compare with':
        'దీనితో పోల్చండి',
    '🌿 Greenness':
        '🌿 పచ్చదనం',
    '🌧️ Rain':
        '🌧️ వర్షం',
    '🌡️ Land heat':
        '🌡️ నేల వేడి',
    '{} vs {}':
        '{} ({}తో పోలిస్తే)',
    '🌍 Selected Year Environmental Readings':
        '🌍 ఎంచుకున్న సంవత్సరం వివరాలు',
    'Average NDVI':
        'సగటు NDVI',
    'Seasonal Rainfall':
        'సీజన్ వర్షపాతం',
    'Land Surface Temperature':
        'నేల ఉపరితల ఉష్ణోగ్రత',
    '💧 Drought Risk Assessment':
        '💧 కరవు ప్రమాద అంచనా',
    'Drought Assessment - {}':
        'కరవు అంచనా - {}',
    'Warning category: {}':
        'హెచ్చరిక స్థాయి: {}',
    'Drought Indicator Score':
        'కరవు సూచిక స్కోరు',
    'Warning Category':
        'హెచ్చరిక స్థాయి',
    'These are preliminary experimental warning signals, not officially validated drought classifications.':
        'ఇవి ప్రాథమిక ప్రయోగాత్మక హెచ్చరికలు మాత్రమే, అధికారికంగా ధృవీకరించిన కరవు వర్గీకరణలు కావు.',
    'No drought assessment available for {}.':
        '{} సంవత్సరానికి కరవు అంచనా అందుబాటులో లేదు.',
    'Historical Drought Assessment':
        'గత సంవత్సరాల కరవు అంచనా',
    'Low':
        'తక్కువ',
    'Moderate':
        'మధ్యస్థం',
    'High':
        'ఎక్కువ',
    'Normal':
        'సాధారణం',
    'Low Risk':
        'తక్కువ ప్రమాదం',
    'Moderate Risk':
        'మధ్యస్థ ప్రమాదం',
    'High Risk':
        'ఎక్కువ ప్రమాదం',
    '🌿 Annual Vegetation Health (NDVI)':
        '🌿 ఏటా పచ్చదనం (NDVI)',
    '🌧️ Annual Rainfall Trend':
        '🌧️ ఏటా వర్షపాతం',
    'Annual Land Surface Temperature':
        'ఏటా నేల ఉపరితల ఉష్ణోగ్రత',
    '📊 Historical Environmental Data':
        '📊 గత పర్యావరణ సమాచారం',
    'Environmental dataset loaded successfully!':
        'పర్యావరణ సమాచారం విజయవంతంగా లోడ్ అయింది!',
    'Aspari Mandal: 2018–2025':
        'ఆస్పరి మండలం: 2018–2025',
    '🗺️ Aspari Mandal - Vegetation Health Map':
        '🗺️ ఆస్పరి మండలం - పచ్చదనం పటం',
    '🌿 Understanding NDVI Values':
        '🌿 NDVI విలువలు అర్థం చేసుకోవడం',
    'Below 0.0':
        '0.0 కంటే తక్కువ',
    'Water or non-vegetated surfaces':
        'నీరు లేదా మొక్కలు లేని ప్రాంతాలు',
    'Very sparse vegetation':
        'చాలా పలుచని పచ్చదనం',
    'Low to moderate vegetation':
        'తక్కువ నుండి మధ్యస్థ పచ్చదనం',
    'Healthy to dense vegetation':
        'ఆరోగ్యకరమైన, దట్టమైన పచ్చదనం',
    'These are approximate interpretation ranges. NDVI alone does not confirm crop health or drought.':
        'ఇవి సుమారు పరిధులు మాత్రమే. NDVI ఒక్కటే పంట ఆరోగ్యాన్ని లేదా కరవును నిర్ధారించదు.',
    'Aspari Mandal Boundary':
        'ఆస్పరి మండలం సరిహద్దు',
    '2025 NDVI Vegetation Health':
        '2025 NDVI పచ్చదనం',
    'NDVI layer: Sentinel-2 median composite, June–October 2025. Green indicates higher NDVI and blue indicates lower NDVI. This is an experimental vegetation monitoring layer.':
        'NDVI పొర: Sentinel-2 మధ్యగత (median) చిత్రం, జూన్–అక్టోబర్ 2025. ఆకుపచ్చ ఎక్కువ NDVIని, నీలం తక్కువ NDVIని సూచిస్తాయి. ఇది ప్రయోగాత్మక పర్యవేక్షణ పొర.',
    '👨\u200d🌾 Vegetation Health Summary':
        '👨\u200d🌾 పచ్చదనం సారాంశం',
    'Average NDVI across Aspari':
        'ఆస్పరి మొత్తం సగటు NDVI',
    'Very low vegetation signal':
        'చాలా తక్కువ పచ్చదనం',
    'The average NDVI is negative. Water or non-vegetated surfaces may contribute to this result.':
        'సగటు NDVI రుణాత్మకంగా ఉంది. నీరు లేదా మొక్కలు లేని ప్రాంతాలు దీనికి కారణం కావచ్చు.',
    'Sparse vegetation signal':
        'పలుచని పచ్చదనం',
    'The area shows generally low vegetation greenness.':
        'ఈ ప్రాంతంలో మొత్తంగా పచ్చదనం తక్కువగా ఉంది.',
    'Low to moderate vegetation signal':
        'తక్కువ నుండి మధ్యస్థ పచ్చదనం',
    'The area shows some vegetation, with varying levels of greenness.':
        'ఈ ప్రాంతంలో కొంత పచ్చదనం ఉంది, చోటును బట్టి మారుతుంది.',
    'Moderate to healthy vegetation signal':
        'మధ్యస్థం నుండి ఆరోగ్యకరమైన పచ్చదనం',
    'The area shows relatively good vegetation greenness.':
        'ఈ ప్రాంతంలో పచ్చదనం బాగానే ఉంది.',
    'High vegetation greenness':
        'అధిక పచ్చదనం',
    'The area shows a relatively strong vegetation signal.':
        'ఈ ప్రాంతంలో పచ్చదనం బలంగా ఉంది.',
    '**Vegetation status:** {}\n\n{}':
        '**పచ్చదనం స్థితి:** {}\n\n{}',
    'Based on the mean NDVI of the June–October 2025 Sentinel-2 composite. This is an area-level indicator, not a crop-specific health diagnosis or drought confirmation.':
        'జూన్–అక్టోబర్ 2025 Sentinel-2 చిత్రం సగటు NDVI ఆధారంగా. ఇది ప్రాంతం మొత్తానికి సంబంధించిన సూచిక; ఒక నిర్దిష్ట పంట ఆరోగ్య నిర్ధారణ లేదా కరవు నిర్ధారణ కాదు.',
    '🛰️ Project Data Sources':
        '🛰️ సమాచార వనరులు',
    'This dashboard is an experimental student research prototype. Results should be validated with field observations before being used for agricultural decisions.':
        'ఈ డాష్\u200cబోర్డ్ ఒక ప్రయోగాత్మక విద్యార్థి పరిశోధన నమూనా. వ్యవసాయ నిర్ణయాలకు ఉపయోగించే ముందు ఫలితాలను పొలంలో పరిశీలించి సరిచూడాలి.',
    '🤖 Next-Period NDVI Prediction':
        '🤖 తదుపరి కాలానికి NDVI అంచనా',
    'Random Forest predictions of vegetation greenness for the next satellite observation period.':
        'తదుపరి ఉపగ్రహ పరిశీలన కాలానికి పచ్చదనంపై Random Forest అంచనాలు.',
    'ML prediction dataset loaded successfully!':
        'ML అంచనాల సమాచారం విజయవంతంగా లోడ్ అయింది!',
    'Prediction Records':
        'అంచనా రికార్డులు',
    'Locations':
        'స్థలాలు',
    'Evaluation Year':
        'మూల్యాంకన సంవత్సరం',
    'Actual vs Predicted NDVI':
        'కొలిచిన మరియు అంచనా NDVI',
    'Actual and predicted values represent mean NDVI across available sample locations for each period.':
        'ప్రతి కాలానికి, అందుబాటులో ఉన్న నమూనా స్థలాల సగటు NDVI విలువలు ఇవి.',
    'This model predicts next-period NDVI using current NDVI and NDWI. It does not directly predict drought.':
        'ఈ మోడల్ ప్రస్తుత NDVI, NDWI ఆధారంగా తదుపరి కాలపు NDVIని అంచనా వేస్తుంది. ఇది నేరుగా కరవును అంచనా వేయదు.',
    'Environmental dataset or map file not found. Please check the data folder.':
        'సమాచార ఫైల్ లేదా పటం ఫైల్ కనబడలేదు. data ఫోల్డర్\u200cను పరిశీలించండి.',
    'Year':
        'సంవత్సరం',
    'Period':
        'కాలం',
    'Location':
        'స్థలం',
    'Rainfall (mm)':
        'వర్షపాతం (మి.మీ)',
    'Temperature (°C)':
        'ఉష్ణోగ్రత (°C)',
    'Actual NDVI':
        'కొలిచిన NDVI',
    'Predicted NDVI':
        'అంచనా NDVI',
}


def tr(text):
    return TELUGU.get(text, text) if telugu else text


column_names = {
    "Year": tr("Year"),
    "period": tr("Period"),
    "point_id": tr("Location"),
    "Rainfall_mm": tr("Rainfall (mm)"),
    "Average_NDVI": tr("Average NDVI"),
    "Average_LST_Celsius": tr("Temperature (°C)"),
    "Drought_Indicator_Score": tr("Drought Indicator Score"),
    "Drought_Risk_Category": tr("Warning Category"),
    "actual_NDVI": tr("Actual NDVI"),
    "predicted_NDVI": tr("Predicted NDVI"),
}

# Colours and design
st.markdown("""
<style>
[data-testid="stMetric"] {
    background: rgba(46, 125, 50, 0.12);
    border-left: 6px solid #2e7d32;
    border-radius: 12px;
    padding: 16px;
    transition: transform 0.2s;
}
[data-testid="stMetric"]:hover { transform: translateY(-4px); }
.banner {
    background: linear-gradient(90deg, #1b5e20, #66bb6a);
    color: white;
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 16px;
}
.banner h1 { color: white; margin: 0; padding: 0; }
</style>
<div class="banner">
<h1>BANNER_TITLE</h1>
BANNER_TEXT
</div>
""".replace("BANNER_TITLE", tr("VEGETATION HEALTH SYSTEM"))
   .replace("BANNER_TEXT", tr("AI-Powered Vegetation Health and Drought Monitoring")),
    unsafe_allow_html=True)

st.write(
    tr("Welcome to FarmerFirst — a satellite-based "
    "environmental monitoring prototype for Aspari Mandal.")
)

st.info(tr("Dashboard setup started successfully!"))

try:
    df = pd.read_csv("data/combined_historical_data.csv")

    # Year selector in the sidebar with a water drop helper
    st.sidebar.header(tr("Select Analysis Year"))
    helper = st.sidebar.empty()
    selected_year = st.sidebar.selectbox(
        tr("Choose a year"),
        df["Year"].tolist(),
        index=len(df) - 1,
        key="year"
    )

    drop_svg = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 220">
    <style>
    .all{animation:bounce 1.6s ease-in-out infinite}
    .wave{transform-origin:150px 130px;animation:wave .8s ease-in-out infinite alternate}
    @keyframes bounce{50%{transform:translateY(-8px)}}
    @keyframes wave{to{transform:rotate(-25deg)}}
    </style>
    <g class="all" stroke="#0d47a1" stroke-width="6" stroke-linecap="round" fill="none">
    <path d="M82 180 L76 208 L62 208 M118 180 L124 208 L138 208"/>
    <path d="M52 130 Q25 140 28 165"/>
    <path class="wave" d="M148 130 Q180 125 178 92"/>
    <path fill="#4fc3f7" d="M100 20 C100 20 45 90 45 130 a55 55 0 0 0 110 0 C155 90 100 20 100 20Z"/>
    <path d="M82 142 Q100 162 118 142"/>
    <g fill="#0d47a1" stroke="none">
    <circle cx="80" cy="118" r="9"/><circle cx="120" cy="118" r="9"/></g>
    <g fill="#ffffff" stroke="none">
    <circle cx="83" cy="115" r="3"/><circle cx="123" cy="115" r="3"/></g>
    </g></svg>
    """
    drop = base64.b64encode(drop_svg.encode()).decode()

    helper.markdown(f"""
    <div style="text-align:center">
    <div style="background:#e1f5fe;color:#0d47a1;border:2px solid #4fc3f7;
    border-radius:16px;padding:10px;font-weight:bold">
    {tr("Please open the list below and select a year!")}<br>
    {tr("You are viewing {}.").format(selected_year)}
    </div>
    <img src="data:image/svg+xml;base64,{drop}" width="160">
    </div>
    """, unsafe_allow_html=True)

    # Only green, dark green, dark blue and sky blue
    year_colours = {
        2018: "GREEN",
        2019: "YELLOW",
        2020: "GREEN",
        2021: "GREEN",
        2022: "black",
        2023: "#2e7d32",
        2024: "#1b5e20",
        2025: "PURPLE"
    }
    year_colour = year_colours.get(int(selected_year), "#2e7d32")

    st.markdown(f"""
    <style>
    .stApp {{
        background-image: linear-gradient(180deg, {year_colour}0d, {year_colour}33);
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background-image: linear-gradient(#4fc3f733, #2e7d3233); }}
    [data-testid="stMetric"] {{
        background: {year_colour}22;
        border-left-color: {year_colour};
    }}
    .banner {{ background: linear-gradient(90deg, {year_colour}, #0288d1); }}

    /* Replace Streamlit's default red highlights */
    [data-testid="stDecoration"] {{ display: none; }}
    [data-baseweb="tab-highlight"] {{ background-color: #2e7d32 !important; }}
    [data-baseweb="tab"]:hover, [data-baseweb="tab"][aria-selected="true"],
    [data-testid="stTab"]:hover, [data-testid="stTab"][aria-selected="true"],
    [data-testid="stTab"]:hover p, [data-testid="stTab"][aria-selected="true"] p {{
        color: #2e7d32 !important;
    }}
    [data-baseweb="select"] > div {{ border-color: #0288d1 !important; }}
    </style>
    """, unsafe_allow_html=True)

    # Soft farmer-friendly look (comes last, so it overrides the styles above)
    st.markdown("""
    <style>
    .stApp {
        background: radial-gradient(700px 420px at 100% 0%, #DCEEFF, transparent 65%),
                    radial-gradient(700px 500px at 0% 100%, #FBE3D5, transparent 60%), #EAF3E5;
        background-attachment: fixed; color: #294735;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label { color: #294735; }
    .block-container { padding-top: 2.5rem; max-width: 1250px; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #DDF1DF, #FFF8E8 55%, #DCEEFF);
        box-shadow: 4px 0 18px rgba(41,71,53,.08);
    }

    /* Banner */
    .banner {
        background: linear-gradient(110deg, #CDEBD1, #FFF0C2 55%, #FBE3D5);
        color: #294735; border-radius: 24px; padding: 26px 30px;
        box-shadow: 0 8px 22px rgba(41,71,53,.12);
    }
    .banner h1 { color: #294735; }

    /* Tabs as rounded buttons */
    [role="tablist"] { gap: 8px; flex-wrap: wrap; }
    [data-testid="stTab"] {
        background: #FFF8E8; border-radius: 99px; padding: 4px 18px;
        transition: transform .2s, background .2s;
    }
    [data-testid="stTab"]:hover { background: #FFF0C2; transform: translateY(-2px); }
    [data-testid="stTab"][aria-selected="true"] { background: #39744A; }
    [data-testid="stTab"][aria-selected="true"] p,
    [data-testid="stTab"]:hover[aria-selected="true"] p { color: #FFF8E8 !important; font-weight: 700; }
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"],
    .react-aria-SelectionIndicator { display: none !important; }

    /* Green language buttons instead of red */
    [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child { background: #39744A !important; }

    /* Cream panel behind each tab */
    [role="tabpanel"] {
        background: rgba(255,248,232,.85); border-radius: 22px; padding: 18px 22px;
        box-shadow: 0 6px 20px rgba(41,71,53,.07);
    }

    /* Value cards in alternating pastel colours */
    [data-testid="stMetric"] {
        background: #DDF1DF; border: none; border-radius: 20px; padding: 16px 18px;
        box-shadow: 0 5px 14px rgba(41,71,53,.10); transition: transform .2s, box-shadow .2s;
    }
    [data-testid="stColumn"]:nth-of-type(2) [data-testid="stMetric"] { background: #DCEEFF; }
    [data-testid="stColumn"]:nth-of-type(3) [data-testid="stMetric"] { background: #FBE3D5; }
    [data-testid="stMetric"]:hover { transform: translateY(-5px); box-shadow: 0 12px 24px rgba(41,71,53,.16); }

    /* Dropdowns, messages, charts, tables and map */
    [data-baseweb="select"] > div, .stSelectbox div[data-baseweb="select"] {
        background: #FFF8E8; border-color: #9CC5A6 !important; border-radius: 12px;
    }
    [data-testid="stAlertContainer"] { border-radius: 16px; }
    [data-testid="stDataFrame"] {
        border-radius: 16px; overflow: hidden; box-shadow: 0 5px 14px rgba(41,71,53,.10);
    }
    iframe { border-radius: 18px; }
    </style>
    """, unsafe_allow_html=True)

    farmer_tab, overview_tab, trends_tab, map_tab, about_tab, ml_tab = st.tabs(
        [tr("👨‍🌾 For Farmers"), tr("Overview"), tr("Trends"), tr("Map (2025)"), tr("About"), tr("ML Prediction")]
    )

    with farmer_tab:
        st.header(tr("👨‍🌾 Check the crop greenness"))

        # 1. Look up one location
        points = pd.read_csv("data/ndvi_2025_predictions.csv")

        col1, col2 = st.columns(2)
        point = col1.selectbox(
            tr("Choose a location number"),
            sorted(points["point_id"].unique()),
            key="point"
        )
        rows = points[points["point_id"] == point].sort_values("period")
        period = col2.selectbox(
            tr("Choose a 2025 period"),
            rows["period"].tolist(),
            index=len(rows) - 1,
            key="period"
        )
        row = rows[rows["period"] == period].iloc[0]
        predicted = row["predicted_NDVI"]
        actual = row["actual_NDVI"]

        if predicted < 0.2:
            st.warning(tr("🟤 Very little green cover expected. Please check the field."))
        elif predicted < 0.4:
            st.info(tr("🟡 Low to moderate green cover expected. Keep watching the field."))
        else:
            st.success(tr("🟢 Good green cover expected."))

        col1, col2 = st.columns(2)
        col1.metric(tr("Model predicted (NDVI)"), f"{predicted:.2f}")
        col2.metric(tr("Satellite measured (NDVI)"), f"{actual:.2f}")
        st.write(
            tr("For this record, the prediction was off by **{:.2f}**.").format(
                abs(predicted - actual)
            )
        )

        if len(rows) > 1:
            st.line_chart(
                rows.set_index("period")[["actual_NDVI", "predicted_NDVI"]]
                .rename(columns=column_names),
                x_label=tr("Period")
            )

        st.caption(
            tr("These are past 2025 results, not today's condition. "
            "Green cover alone does not show crop disease or water need.")
        )

        # 2. Compare the sidebar year with another year
        st.divider()
        st.subheader(tr("📅 How was {} compared with another year?").format(int(selected_year)))

        other_year = st.selectbox(
            tr("Compare with"),
            [y for y in df["Year"].tolist() if y != selected_year],
            key="other_year"
        )
        now = df[df["Year"] == selected_year].iloc[0]
        then = df[df["Year"] == other_year].iloc[0]

        for column, label, key, unit, digits in zip(
            st.columns(3),
            [tr("🌿 Greenness"), tr("🌧️ Rain"), tr("🌡️ Land heat")],
            ["Average_NDVI", "Rainfall_mm", "Average_LST_Celsius"],
            ["", " mm", " °C"],
            [3, 1, 1]
        ):
            change = now[key] - then[key]
            column.metric(
                label,
                f"{now[key]:.{digits}f}{unit}",
                tr("{} vs {}").format(f"{change:+.{digits}f}{unit}", int(other_year)),
                delta_color="off"
            )

    with overview_tab:
        selected_data = df[df["Year"] == selected_year].iloc[0]

        st.subheader(tr("🌍 Selected Year Environmental Readings"))

        col1, col2, col3 = st.columns(3)

        col1.metric(
            tr("Average NDVI"),
            f"{selected_data['Average_NDVI']:.3f}"
        )

        col2.metric(
            tr("Seasonal Rainfall"),
            f"{selected_data['Rainfall_mm']:.1f} mm"
        )

        col3.metric(
            tr("Land Surface Temperature"),
            f"{selected_data['Average_LST_Celsius']:.1f} °C"
        )

        # Drought warning information
        st.header(tr("💧 Drought Risk Assessment"))

        drought_df = pd.read_csv(
            "data/drought_risk_assessment_complete_ndvi.csv"
        )

        selected_drought = drought_df[
            drought_df["Year"] == selected_year
        ]

        if not selected_drought.empty:
            selected_drought = selected_drought.iloc[0]

            st.subheader(
                tr("Drought Assessment - {}").format(int(selected_year))
            )

            score = selected_drought["Drought_Indicator_Score"]
            message = tr("Warning category: {}").format(tr(selected_drought['Drought_Risk_Category']))

            # Green for low scores, blue for higher scores
            if score < 2:
                st.success(message, icon="🌿")
            else:
                st.info(message, icon="💧")

            col1, col2 = st.columns(2)

            col1.metric(
                tr("Drought Indicator Score"),
                f"{selected_drought['Drought_Indicator_Score']} / 3"
            )

            col2.metric(
                tr("Warning Category"),
                tr(selected_drought['Drought_Risk_Category'])
            )

            st.caption(
                tr("These are preliminary experimental warning signals, "
                "not officially validated drought classifications.")
            )

        else:
            st.info(
                tr("No drought assessment available for {}.").format(int(selected_year))
            )

        st.subheader(tr("Historical Drought Assessment"))

        st.dataframe(
            drought_df[
                [
                    "Year",
                    "Drought_Indicator_Score",
                    "Drought_Risk_Category"
                ]
            ].assign(Drought_Risk_Category=drought_df["Drought_Risk_Category"].map(tr)),
            use_container_width=True,
            hide_index=True,
            column_config=column_names
        )

    with trends_tab:
        # Annual NDVI Trend
        st.subheader(tr("🌿 Annual Vegetation Health (NDVI)"))
        ndvi_chart = df.set_index("Year")[["Average_NDVI"]]
        st.line_chart(ndvi_chart, color="#2e7d32", x_label=tr("Year"), y_label="NDVI")

        # Annual rainfall trend
        st.subheader(tr("🌧️ Annual Rainfall Trend"))

        rainfall_chart = df[["Year", "Rainfall_mm"]].copy()
        rainfall_chart["Year"] = rainfall_chart["Year"].astype(str)

        st.line_chart(
            rainfall_chart,
            x="Year",
            y="Rainfall_mm",
            x_label=tr("Year"),
            y_label=tr("Rainfall (mm)"),
            color="green"
        )

        # Annual land surface temperature
        st.subheader(tr("Annual Land Surface Temperature"))

        temperature_chart = df[["Year", "Average_LST_Celsius"]].copy()
        temperature_chart["Year"] = temperature_chart["Year"].astype(str)

        st.line_chart(
            temperature_chart,
            x="Year",
            y="Average_LST_Celsius",
            x_label=tr("Year"),
            y_label=tr("Temperature (°C)"),
            color="#1b5e20"
        )

        st.subheader(tr("📊 Historical Environmental Data"))
        st.success(tr("Environmental dataset loaded successfully!"))
        st.subheader(tr("Aspari Mandal: 2018–2025"))
        st.dataframe(df, use_container_width=True, column_config=column_names)

    with map_tab:
        # Interactive Aspari Mandal Map with NDVI Overlay
        st.header(tr("🗺️ Aspari Mandal - Vegetation Health Map"))

        boundary_path = "data/aspari_mandal_boundary.geojson"
        ndvi_path = "data/ndvi_aspari_2025.tif"

        # Create satellite basemap
        aspari_map = folium.Map(
            location=[15.25, 77.45],
            zoom_start=11,
            tiles="Esri.WorldImagery"
        )

        # Understanding NDVI values
        st.subheader(tr("🌿 Understanding NDVI Values"))

        legend = [
            ("#0d47a1", tr("Below 0.0"), tr("Water or non-vegetated surfaces")),
            ("#4fc3f7", "0.0 – 0.2", tr("Very sparse vegetation")),
            ("#43a047", "0.2 – 0.4", tr("Low to moderate vegetation")),
            ("#1b5e20", "0.4 – 1.0", tr("Healthy to dense vegetation"))
        ]
        for colour, value_range, meaning in legend:
            st.markdown(
                f'<span style="display:inline-block;width:16px;height:16px;'
                f'background:{colour};border-radius:4px"></span> '
                f'<b>{value_range}</b>: {meaning}',
                unsafe_allow_html=True
            )

        st.caption(
            tr("These are approximate interpretation ranges. "
            "NDVI alone does not confirm crop health or drought.")
        )

        # Add Aspari Mandal boundary
        folium.GeoJson(
            boundary_path,
            name=tr("Aspari Mandal Boundary"),
            style_function=lambda feature: {
                "fillColor": "green",
                "color": "white",
                "weight": 3,
                "fillOpacity": 0.05
            }
        ).add_to(aspari_map)

        # Read actual NDVI GeoTIFF
        with rasterio.open(ndvi_path) as src:
            ndvi_data = src.read(1, masked=True)
            raster_bounds = src.bounds
            ndvi_values = ndvi_data.filled(np.nan)

        # Convert NDVI values into colours
        valid_pixels = np.isfinite(ndvi_values)

        ndvi_colours = ListedColormap(
            ["#0d47a1", "#4fc3f7", "#43a047", "#1b5e20"]
        )
        ndvi_ranges = BoundaryNorm([-1, 0, 0.2, 0.4, 1], ndvi_colours.N)

        rgba_image = ndvi_colours(
            ndvi_ranges(np.clip(np.nan_to_num(ndvi_values), -1, 0.999))
        )

        # Make invalid pixels transparent
        rgba_image[:, :, 3] = np.where(
            valid_pixels,
            0.75,
            0
        )

        rgba_image = (
            rgba_image * 255
        ).astype(np.uint8)

        # Add actual NDVI raster to Folium map
        folium.raster_layers.ImageOverlay(
            image=rgba_image,
            bounds=[
                [raster_bounds.bottom, raster_bounds.left],
                [raster_bounds.top, raster_bounds.right]
            ],
            opacity=1,
            name=tr("2025 NDVI Vegetation Health")
        ).add_to(aspari_map)

        # Automatically fit map to NDVI raster
        aspari_map.fit_bounds([
            [raster_bounds.bottom, raster_bounds.left],
            [raster_bounds.top, raster_bounds.right]
        ])

        # Add map layer selector
        folium.LayerControl().add_to(aspari_map)

        # Display completed map
        st_folium(
            aspari_map,
            width=1000,
            height=600
        )

        st.caption(
            tr("NDVI layer: Sentinel-2 median composite, "
            "June–October 2025. Green indicates higher "
            "NDVI and blue indicates lower NDVI. "
            "This is an experimental vegetation monitoring layer.")
        )

        # Farmer-friendly vegetation summary
        st.divider()
        st.subheader(tr("👨‍🌾 Vegetation Health Summary"))

        ndvi_mean = float(np.nanmean(ndvi_values))

        st.metric(
            tr("Average NDVI across Aspari"),
            f"{ndvi_mean:.3f}"
        )

        if ndvi_mean < 0:
            vegetation_status = tr("Very low vegetation signal")
            explanation = (
                tr("The average NDVI is negative. Water or "
                "non-vegetated surfaces may contribute to this result.")
            )

        elif ndvi_mean < 0.2:
            vegetation_status = tr("Sparse vegetation signal")
            explanation = (
                tr("The area shows generally low vegetation greenness.")
            )

        elif ndvi_mean < 0.4:
            vegetation_status = tr("Low to moderate vegetation signal")
            explanation = (
                tr("The area shows some vegetation, with varying "
                "levels of greenness.")
            )

        elif ndvi_mean < 0.6:
            vegetation_status = tr("Moderate to healthy vegetation signal")
            explanation = (
                tr("The area shows relatively good vegetation greenness.")
            )

        else:
            vegetation_status = tr("High vegetation greenness")
            explanation = (
                tr("The area shows a relatively strong vegetation signal.")
            )

        st.info(
            tr("**Vegetation status:** {}\n\n{}").format(vegetation_status, explanation)
        )

        st.caption(
            tr("Based on the mean NDVI of the June–October 2025 "
            "Sentinel-2 composite. This is an area-level indicator, "
            "not a crop-specific health diagnosis or drought confirmation.")
        )

    with about_tab:
        # Project Data Sources
        st.header(tr("🛰️ Project Data Sources"))

        about_en = """
        | Dataset | Purpose | Data period |
        |---|---|---|
        | Sentinel-2 | Vegetation monitoring (NDVI) | 2018–2025 |
        | CHIRPS | Seasonal rainfall monitoring | 2018–2025 |
        | MODIS | Land surface temperature monitoring | 2018–2025 |

        **Study Area:** Aspari Mandal, Kurnool District, Andhra Pradesh.

        **Season:** Kharif (June–October).

        **Data Platform:** Google Earth Engine.
        """
        about_te = """
        | సమాచారం | ఉపయోగం | కాలం |
        |---|---|---|
        | Sentinel-2 | పచ్చదనం పర్యవేక్షణ (NDVI) | 2018–2025 |
        | CHIRPS | సీజన్ వర్షపాతం పర్యవేక్షణ | 2018–2025 |
        | MODIS | నేల ఉపరితల ఉష్ణోగ్రత పర్యవేక్షణ | 2018–2025 |

        **అధ్యయన ప్రాంతం:** ఆస్పరి మండలం, కర్నూలు జిల్లా, ఆంధ్రప్రదేశ్.

        **సీజన్:** ఖరీఫ్ (జూన్–అక్టోబర్).

        **సమాచార వేదిక:** Google Earth Engine.
        """
        st.markdown(about_te if telugu else about_en)

        st.caption(
            tr("This dashboard is an experimental student research prototype. "
            "Results should be validated with field observations before "
            "being used for agricultural decisions.")
        )


    with ml_tab:
        st.header(tr("🤖 Next-Period NDVI Prediction"))

        st.write(
            tr("Random Forest predictions of vegetation greenness "
            "for the next satellite observation period.")
        )

        # Load verified prediction results
        prediction_df = pd.read_csv(
            "data/ndvi_2025_predictions.csv"
        )

        st.success(tr("ML prediction dataset loaded successfully!"))

        col1, col2, col3 = st.columns(3)

        col1.metric(
            tr("Prediction Records"),
            len(prediction_df)
        )

        col2.metric(
            tr("Locations"),
            prediction_df["point_id"].nunique()
        )

        col3.metric(
            tr("Evaluation Year"),
            "2025"
        )

        # Average actual and predicted NDVI by period
        period_results = (
            prediction_df
            .groupby("period")[
                ["actual_NDVI", "predicted_NDVI"]
            ]
            .mean()
            .reset_index()
        )

        st.subheader(tr("Actual vs Predicted NDVI"))

        st.line_chart(
            period_results.set_index("period")[
                ["actual_NDVI", "predicted_NDVI"]
            ].rename(columns=column_names),
            x_label=tr("Period")
        )

        st.caption(
            tr("Actual and predicted values represent mean NDVI "
            "across available sample locations for each period.")
        )

        st.subheader(tr("Prediction Records"))

        st.dataframe(
            prediction_df,
            use_container_width=True,
            hide_index=True,
            column_config=column_names
        )

        st.info(
            tr("This model predicts next-period NDVI using current "
            "NDVI and NDWI. It does not directly predict drought.")
        )

except FileNotFoundError:
    st.info(
        tr("Environmental dataset or map file not found. "
        "Please check the data folder.")
    )