import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Customer Targeting System",
    page_icon="🎯",
    layout="wide"
)

@st.cache_data(ttl=0)
def load_data():
    return pd.read_csv('processed_data.csv')

@st.cache_resource
def load_models():
    model_treated = pickle.load(open('model_treated.pkl', 'rb'))
    model_control = pickle.load(open('model_control.pkl', 'rb'))
    return model_treated, model_control

df = load_data()
model_treated, model_control = load_models()

st.sidebar.title("🎯 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Campaign Dashboard",
     "Customer Segment Explorer",
     "Predict New Customer",
     "ROI Simulator"]
)

if page == "Campaign Dashboard":
    st.title("📊 Campaign Intelligence Dashboard")
    st.markdown("**Customer Targeting Using Causal Inference & Uplift Modelling**")
    st.markdown("---")

    total = len(df)
    persuadables = len(df[df['segment_label'] == 'Persuadable'])
    sleeping_dogs = len(df[df['segment_label'] == 'Sleeping Dog'])

    treated_conv = df[df['treatment'] == 1]['conversion'].mean()
    control_conv = df[df['treatment'] == 0]['conversion'].mean()
    naive_ate = treated_conv - control_conv
    true_ate = df[df['segment_label'] == 'Persuadable']['uplift_score'].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total:,}")
    col2.metric("Persuadable Customers", f"{persuadables:,}",
                f"{persuadables/total*100:.1f}% of total")
    col3.metric("Naive Campaign Effect", f"{naive_ate*100:.2f}%",
                "Simple conversion comparison")
    col4.metric("True Causal Effect", f"{true_ate*100:.2f}%",
                f"vs naive {naive_ate*100:.2f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Naive vs True Campaign Effect")
        fig = go.Figure()
        fig.add_bar(
            x=['Naive Effect', 'True Causal Effect'],
            y=[naive_ate * 100, true_ate * 100],
            marker_color=['#F44336', '#4CAF50'],
            text=[f'{naive_ate*100:.2f}%', f'{true_ate*100:.2f}%'],
            textposition='outside'
        )
        fig.update_layout(
            yaxis_title="Conversion Rate Increase (%)",
            showlegend=False,
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Customer Segment Distribution")
        seg_counts = df['segment_label'].value_counts()
        colors_map = {
            'Persuadable': '#4CAF50',
            'Sure Thing': '#2196F3',
            'Lost Cause': '#9E9E9E',
            'Sleeping Dog': '#F44336'
        }
        fig2 = px.pie(
            values=seg_counts.values,
            names=seg_counts.index,
            color=seg_counts.index,
            color_discrete_map=colors_map,
            hole=0.4
        )
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("What This Means")
    col1, col2 = st.columns(2)
    with col1:
        st.error(
            f"❌ Naive analysis claims the campaign caused "
            f"**{naive_ate*100:.2f}%** more conversions"
        )
        st.warning(
            f"⚠️ **{sleeping_dogs:,} Sleeping Dog customers** "
            f"are being actively harmed by receiving emails"
        )
    with col2:
        st.success(
            f"✅ True causal effect on Persuadables is "
            f"**{true_ate*100:.2f}%** — far higher than naive estimate"
        )
        st.info(
            f"💡 Only **{persuadables:,} Persuadables** "
            f"actually need to be emailed"
        )

elif page == "Customer Segment Explorer":
    st.title("🔍 Customer Segment Explorer")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        selected_segments = st.multiselect(
            "Filter by Segment",
            options=['Persuadable', 'Sure Thing', 'Lost Cause', 'Sleeping Dog'],
            default=['Persuadable', 'Sure Thing', 'Lost Cause', 'Sleeping Dog']
        )
    with col2:
        selected_channel = st.multiselect(
            "Filter by Channel",
            options=df['channel'].unique().tolist(),
            default=df['channel'].unique().tolist()
        )
    with col3:
        spend_range = st.slider(
            "Filter by Past Spend",
            min_value=int(df['history'].min()),
            max_value=int(df['history'].max()),
            value=(int(df['history'].min()), int(df['history'].max()))
        )

    filtered = df[
        (df['segment_label'].isin(selected_segments)) &
        (df['channel'].isin(selected_channel)) &
        (df['history'] >= spend_range[0]) &
        (df['history'] <= spend_range[1])
    ]

    st.markdown(f"**Showing {len(filtered):,} customers**")

    colors_map = {
        'Persuadable': '#4CAF50',
        'Sure Thing': '#2196F3',
        'Lost Cause': '#9E9E9E',
        'Sleeping Dog': '#F44336'
    }

    sample_plot = filtered.sample(min(2000, len(filtered)), random_state=42)
    fig = px.scatter(
        sample_plot,
        x='history',
        y='uplift_score',
        color='segment_label',
        color_discrete_map=colors_map,
        hover_data=['recency', 'channel', 'zip_code'],
        title='Customer Uplift Score vs Past Spend',
        labels={
            'history': 'Past Spend',
            'uplift_score': 'Uplift Score',
            'segment_label': 'Segment'
        }
    )
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segment Summary")
    summary = filtered.groupby('segment_label').agg(
        Count=('uplift_score', 'count'),
        Avg_Uplift=('uplift_score', 'mean'),
        Avg_Spend=('history', 'mean'),
        Conversion_Rate=('conversion', 'mean')
    ).round(3).reset_index()
    st.dataframe(summary, use_container_width=True)

elif page == "Predict New Customer":
    st.title("🤖 Predict Customer Segment")
    st.markdown("Enter a customer's details to get their segment and recommendation.")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        recency = st.slider("Months Since Last Purchase", 1, 24, 6)
        history = st.slider("Past Spend Amount (Rs)", 0, 5000, 500)
        mens = st.selectbox(
            "Bought Men's Products Before?", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )
    with col2:
        womens = st.selectbox(
            "Bought Women's Products Before?", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )
        zip_option = st.selectbox(
            "Region Type", ["Urban", "Suburban", "Rural"]
        )
        channel_option = st.selectbox(
            "Shopping Channel", ["Web", "Phone", "Multichannel"]
        )

    zip_map = {"Urban": 2, "Suburban": 1, "Rural": 0}
    channel_map = {"Web": 2, "Phone": 1, "Multichannel": 0}
    zip_enc = zip_map[zip_option]
    channel_enc = channel_map[channel_option]

    input_data = np.array([[recency, history, mens, womens,
                            zip_enc, channel_enc]])

    if st.button("🎯 Predict Segment", type="primary"):
        prob_treated = model_treated.predict_proba(input_data)[0][1]
        prob_control = model_control.predict_proba(input_data)[0][1]
        uplift = prob_treated - prob_control
        priority = uplift * history

        if uplift > 0.05:
            segment = "Persuadable"
            recommendation = "SEND EMAIL — This customer genuinely responds to campaigns"
            flag = "success"
            icon = "✅"
        elif uplift < -0.02:
            segment = "Sleeping Dog"
            recommendation = "DO NOT EMAIL — Campaign will reduce their purchase probability"
            flag = "error"
            icon = "🚫"
        elif prob_control > 0.1:
            segment = "Sure Thing"
            recommendation = "SKIP CAMPAIGN — They will buy anyway. Save the budget."
            flag = "info"
            icon = "💙"
        else:
            segment = "Lost Cause"
            recommendation = "SKIP CAMPAIGN — Not responsive to emails at this time"
            flag = "warning"
            icon = "⚠️"

        st.markdown("---")
        st.subheader("Prediction Result")
        col1, col2, col3 = st.columns(3)
        col1.metric("Segment", f"{icon} {segment}")
        col2.metric("Uplift Score", f"{uplift:.3f}")
        col3.metric("Priority Score", f"{priority:.1f}")

        if flag == "success":
            st.success(f"**Recommendation:** {recommendation}")
        elif flag == "error":
            st.error(f"**Recommendation:** {recommendation}")
        elif flag == "info":
            st.info(f"**Recommendation:** {recommendation}")
        else:
            st.warning(f"**Recommendation:** {recommendation}")

        st.subheader("Why This Prediction?")
        explanation = f"This customer has an uplift score of {uplift:.3f}. "
        if recency <= 6:
            explanation += "They purchased recently showing active engagement. "
        else:
            explanation += "They have not purchased recently which reduces responsiveness. "
        if history > 500:
            explanation += "Their high past spend indicates a valuable customer. "
        else:
            explanation += "Their past spend is moderate. "
        if channel_option == "Web":
            explanation += "Web shoppers tend to respond better to email campaigns. "
        if segment == "Persuadable":
            explanation += "Overall this profile shows strong positive response to campaigns."
        elif segment == "Sleeping Dog":
            explanation += "Overall this profile shows negative response to promotional emails."
        else:
            explanation += "Overall this profile shows neutral response to campaigns."
        st.write(explanation)

elif page == "ROI Simulator":
    st.title("💰 ROI Simulator")
    st.markdown("Adjust targeting threshold and see live budget impact.")
    st.markdown("---")

    cost_per_email = st.slider("Cost per Email (Rs)", 1, 50, 10)
    targeting_pct = st.slider(
        "Target top X% of customers by uplift score",
        5, 100, 30
    )

    total = len(df)
    threshold_rank = int(total * targeting_pct / 100)
    top_customers = df.nlargest(threshold_rank, 'uplift_score')

    cost_current = total * cost_per_email
    cost_model = threshold_rank * cost_per_email
    savings = cost_current - cost_model
    saving_pct = (savings / cost_current) * 100

    revenue_current = df[df['conversion'] == 1]['spend'].sum()
    revenue_model = top_customers[
        top_customers['conversion'] == 1]['spend'].sum()
    revenue_pct = (revenue_model / revenue_current * 100)

    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Targeted", f"{threshold_rank:,}",
                f"{targeting_pct}% of total")
    col2.metric("Campaign Cost", f"Rs {cost_model:,}",
                f"-Rs {savings:,} saved")
    col3.metric("Budget Saved", f"{saving_pct:.1f}%")
    col4.metric("Revenue Retained", f"{revenue_pct:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_bar(
            name='Current (All)',
            x=['Cost'],
            y=[cost_current],
            marker_color='#F44336'
        )
        fig.add_bar(
            name=f'Model (Top {targeting_pct}%)',
            x=['Cost'],
            y=[cost_model],
            marker_color='#4CAF50'
        )
        fig.update_layout(
            title='Campaign Cost Comparison',
            barmode='group',
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure()
        fig2.add_bar(
            name='Current',
            x=['Revenue'],
            y=[revenue_current],
            marker_color='#2196F3'
        )
        fig2.add_bar(
            name=f'Model (Top {targeting_pct}%)',
            x=['Revenue'],
            y=[revenue_model],
            marker_color='#4CAF50'
        )
        fig2.update_layout(
            title='Revenue Comparison',
            barmode='group',
            height=350
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    if saving_pct > 40 and revenue_pct > 70:
        st.success(
            f"✅ By targeting only the top {targeting_pct}% of customers "
            f"by uplift score, you save **{saving_pct:.1f}%** of campaign budget "
            f"while retaining **{revenue_pct:.1f}%** of campaign revenue. "
            f"That is Rs {savings:,} saved."
        )
    else:
        st.info(
            f"ℹ️ Targeting top {targeting_pct}% saves "
            f"**{saving_pct:.1f}%** budget and retains "
            f"**{revenue_pct:.1f}%** revenue. "
            f"Try lowering the slider for better savings."
        )