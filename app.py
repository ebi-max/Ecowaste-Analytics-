import streamlit as st
import pandas as pd
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EcoWaste Analytics",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f9f5;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    color: #168447;
    font-weight: 800;
}

h2, h3 {
    color: #176b3a;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #dceadd;
}

[data-testid="stSidebar"] {
    background-color: #edf5ee;
}

.stTabs [data-baseweb="tab"] {
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# DATASET
# ==========================================

data = {
    "Waste Category": [
        "Cardboard",
        "Glass",
        "Metal",
        "Paper",
        "Plastic",
        "Trash"
    ],
    "Images": [
        403,
        501,
        410,
        594,
        482,
        137
    ],
    "F1 Score": [
        0.88,
        0.80,
        0.76,
        0.81,
        0.83,
        0.56
    ],
    "Recyclable": [
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "Special handling"
    ]
}

df = pd.DataFrame(data)

TOTAL_IMAGES = int(df["Images"].sum())

dataset_split = pd.DataFrame({
    "Dataset Split": [
        "Training",
        "Validation",
        "Testing"
    ],
    "Images": [
        1768,
        379,
        380
    ]
})

# ==========================================
# HEADER
# ==========================================

st.title("♻️ EcoWaste Analytics")

st.subheader(
    "Smart Waste Data Intelligence"
)

st.markdown("""
Welcome to **EcoWaste Analytics**, an interactive data
analysis and visualisation platform designed to explore
waste classification datasets and machine learning
performance.

The project demonstrates how data analytics can support
environmental awareness and smarter waste management.
""")

st.success(
    "3MTT DeepTech_Ready | Data Analysis & Visualisation"
)

st.markdown("---")


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("♻️ EcoWaste Analytics")

st.sidebar.caption(
    "Smart Waste Data Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Explorer",
        "Model Performance",
        "Environmental Insights",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Project developed for the 3MTT DeepTech_Ready "
    "Data Santa Challenge."
)

st.sidebar.markdown(
    "**Developer:** Ebieme Bassey"
)

st.sidebar.markdown(
    "**Organisation:** Ebiklean Global"
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Analytics Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Images",
        f"{TOTAL_IMAGES:,}"
    )

    col2.metric(
        "Waste Categories",
        "6"
    )

    col3.metric(
        "Test Accuracy",
        "80%"
    )

    col4.metric(
        "Test Samples",
        "380"
    )

    st.info(
        "Dataset image counts represent the composition "
        "of the image collection, not actual waste "
        "generation in a community."
    )

    st.markdown("---")

    st.subheader("Waste Category Distribution")

    left, right = st.columns(2)

    with left:

        fig_bar = px.bar(
            df,
            x="Waste Category",
            y="Images",
            color="Waste Category",
            text="Images",
            title="Images per Waste Category"
        )

        fig_bar.update_layout(
            showlegend=False,
            xaxis_title="Waste Category",
            yaxis_title="Number of Images"
        )

        st.plotly_chart(
            fig_bar,
            use_container_width=True
        )

    with right:

        fig_pie = px.pie(
            df,
            names="Waste Category",
            values="Images",
            hole=0.45,
            title="Dataset Composition"
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Dataset Split")

    fig_split = px.bar(
        dataset_split,
        x="Dataset Split",
        y="Images",
        color="Dataset Split",
        text="Images",
        title="Training, Validation and Testing"
    )

    st.plotly_chart(
        fig_split,
        use_container_width=True
    )

    st.subheader("Quick Data Insights")

    largest = df.loc[
        df["Images"].idxmax(),
        "Waste Category"
    ]

    smallest = df.loc[
        df["Images"].idxmin(),
        "Waste Category"
    ]

    a, b = st.columns(2)

    a.success(
        f"Largest category: {largest}"
    )

    b.warning(
        f"Smallest category: {smallest}"
    )


# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.header("🔍 Dataset Explorer")

    st.write(
        "Explore the waste classification dataset "
        "using interactive category filters."
    )

    selected = st.multiselect(
        "Select categories",
        df["Waste Category"].tolist(),
        default=df["Waste Category"].tolist()
    )

    filtered = df[
        df["Waste Category"].isin(selected)
    ]

    if filtered.empty:

        st.warning(
            "Please select at least one category."
        )

    else:

        st.metric(
            "Selected Dataset Images",
            f"{filtered['Images'].sum():,}"
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            filtered,
            x="Waste Category",
            y="Images",
            color="Waste Category",
            text="Images",
            title="Filtered Dataset Analysis"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        csv = filtered.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Selected Dataset",
            data=csv,
            file_name="ecowaste_dataset.csv",
            mime="text/csv"
        )

        st.subheader("Category Statistics")

        st.dataframe(
            filtered.describe(),
            use_container_width=True
        )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("🤖 AI Model Performance")

    st.write(
        "This section presents the recorded evaluation "
        "metrics from the EcoSort waste classification model."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test Accuracy",
        "80%"
    )

    c2.metric(
        "Testing Images",
        "380"
    )

    c3.metric(
        "ONNX Agreement",
        "100%"
    )

    st.markdown("---")

    st.subheader("F1 Score by Waste Category")

    fig_f1 = px.bar(
        df,
        x="Waste Category",
        y="F1 Score",
        color="Waste Category",
        text=df["F1 Score"].map(
            lambda x: f"{x:.0%}"
        ),
        range_y=[0, 1],
        title="Model Classification Performance"
    )

    fig_f1.update_layout(
        yaxis_tickformat=".0%"
    )

    st.plotly_chart(
        fig_f1,
        use_container_width=True
    )

    st.subheader("Performance Records")

    performance = df[
        ["Waste Category", "F1 Score"]
    ].copy()

    performance["F1 Score"] = (
        performance["F1 Score"] * 100
    ).round(1)

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    st.warning("""
    The Trash category has the lowest recorded F1-score
    at 56%. This indicates an opportunity to improve
    classification performance through additional
    representative training data and model tuning.
    """)

    st.caption(
        "F1-score is the harmonic mean of precision and recall."
    )


# ==========================================
# ENVIRONMENTAL INSIGHTS
# ==========================================

elif page == "Environmental Insights":

    st.header("🌍 Environmental Insights")

    st.write(
        "Explore the recycling relevance of the "
        "materials represented in the dataset."
    )

    recyclable = df[
        df["Recyclable"] == "Yes"
    ]

    recyclable_images = int(
        recyclable["Images"].sum()
    )

    non_recyclable_images = (
        TOTAL_IMAGES - recyclable_images
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Images in Recyclable Categories",
        f"{recyclable_images:,}"
    )

    col2.metric(
        "Images in Other Category",
        f"{non_recyclable_images:,}"
    )

    st.markdown("---")

    st.subheader("Recycling Categories")

    for _, row in df.iterrows():

        with st.expander(
            f"♻️ {row['Waste Category']}"
        ):

            st.write(
                f"Dataset images: {row['Images']}"
            )

            st.write(
                f"Recycling classification: {row['Recyclable']}"
            )

    st.info("""
    Environmental note:

    Cardboard, glass, metal, paper and many plastics
    can be recycled when properly sorted and processed.

    General waste may require specialised sorting and
    disposal depending on its composition.

    Actual recyclability depends on local facilities,
    contamination and material type.
    """)

    st.caption(
        "These figures describe dataset categories, "
        "not measured recycling rates."
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.header("ℹ️ About EcoWaste Analytics")

    st.markdown("""
    ### Project Overview

    EcoWaste Analytics is an interactive data analysis
    and visualisation platform developed as an extension
    of the EcoSort AI waste classification project.

    ### Problem Statement

    Waste classification datasets contain valuable
    information, but raw figures can be difficult to
    interpret without effective visualisation.

    ### Project Objectives

    1. Analyse waste classification data.
    2. Visualise waste category distribution.
    3. Explore dataset composition.
    4. Present machine learning evaluation metrics.
    5. Identify opportunities for model improvement.
    6. Support environmental data awareness.

    ### Technology Stack

    - Python
    - Streamlit
    - Pandas
    - Plotly

    ### Dataset

    The project uses the recorded EcoSort / TrashNet
    image collection statistics containing 2,527 images.

    ### Machine Learning Results

    - Overall test accuracy: 80%.
    - Cardboard F1-score: 88%.
    - Glass F1-score: 80%.
    - Metal F1-score: 76%.
    - Paper F1-score: 81%.
    - Plastic F1-score: 83%.
    - Trash F1-score: 56%.

    ### Future Development

    - Integration of verified waste collection records.
    - Geographic waste analytics.
    - Real-world recycling performance monitoring.
    - Additional AI classification capabilities.
    - Environmental reporting.

    ### Developer

    **Ebieme Bassey**

    **Ebiklean Global**

    ### Programme

    3MTT DeepTech_Ready

    **Specialisation:** Data Analysis & Visualisation.
    """)

    st.success(
        "Turning waste classification data into "
        "meaningful environmental insights."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;">
        <p><b>♻️ EcoWaste Analytics</b></p>
        <p>Smart Waste Data Intelligence</p>
        <p>Built with Python, Streamlit, Pandas and Plotly.</p>
        <p>3MTT DeepTech_Ready | 2026</p>
    </div>
    """,
    unsafe_allow_html=True
)
