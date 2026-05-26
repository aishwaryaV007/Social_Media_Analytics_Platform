def load_css():

    return """
    <style>

    /* ---------------- MAIN BACKGROUND ---------------- */

    .stApp {
        background-color: #050816;
        color: white;
    }

    /* ---------------- TITLE ---------------- */

    .main-title {
        font-size: 52px;
        font-weight: 800;
        color: white;
        margin-bottom: 10px;
    }

    .subtitle {
        font-size: 20px;
        color: #94A3B8;
        margin-bottom: 30px;
    }

    /* ---------------- KPI CARDS ---------------- */

    .metric-card {
        background: linear-gradient(
            145deg,
            #0f172a,
            #111827
        );

        padding: 25px;

        border-radius: 20px;

        border: 1px solid rgba(255,255,255,0.08);

        box-shadow:
            0 0 20px rgba(0,0,0,0.4);

        transition: 0.3s;
    }

    .metric-card:hover {

        transform: translateY(-5px);

        box-shadow:
            0 0 30px rgba(59,130,246,0.3);
    }

    /* ---------------- SECTION HEADINGS ---------------- */

    .section-title {

        font-size: 34px;

        font-weight: 700;

        margin-top: 30px;

        margin-bottom: 20px;

        color: white;
    }

    /* ---------------- INSIGHT BOX ---------------- */

    .insight-box {

        background: linear-gradient(
            90deg,
            #0f766e,
            #064e3b
        );

        padding: 18px;

        border-radius: 14px;

        margin-top: 15px;

        color: white;

        font-size: 18px;
    }

    /* ---------------- SIDEBAR ---------------- */

    section[data-testid="stSidebar"] {

        background-color: #111827;

        border-right:
            1px solid rgba(255,255,255,0.08);
    }

    /* ---------------- BUTTON ---------------- */

    .stButton>button {

        background: linear-gradient(
            90deg,
            #2563eb,
            #7c3aed
        );

        color: white;

        border: none;

        border-radius: 12px;

        padding: 12px 25px;

        font-weight: 600;

        transition: 0.3s;
    }

    .stButton>button:hover {

        transform: scale(1.03);

        box-shadow:
            0 0 20px rgba(59,130,246,0.4);
    }

    /* ---------------- DATAFRAME ---------------- */

    .stDataFrame {

        border-radius: 14px;

        overflow: hidden;
    }

    </style>
    """