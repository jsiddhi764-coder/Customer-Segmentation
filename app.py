import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

st.set_page_config(page_title="Customer Insights Dashboard", page_icon="🛍️", layout="wide")

st.title("🛍️ Customer Segmentation & Association Mining Dashboard")
st.caption("K-Means clustering + Apriori association rules | Sample retail dataset")

@st.cache_data
def create_sample_data():
    rng = np.random.default_rng(42)
    categories = ["Electronics", "Clothing", "Groceries", "Beauty", "Home"]
    customers = []
    transactions = []

    # Three intentionally different customer behaviour groups
    group_specs = [
        (110, [0.55, 0.10, 0.10, 0.05, 0.20], 850, 5),
        (100, [0.05, 0.15, 0.60, 0.15, 0.05], 260, 12),
        (90,  [0.10, 0.50, 0.10, 0.20, 0.10], 480, 8),
    ]
    customer_id = 1
    transaction_id = 1
    for count, probs, avg_spend, avg_frequency in group_specs:
        for _ in range(count):
            frequency = max(1, int(rng.poisson(avg_frequency)))
            total_spend = max(50, rng.normal(avg_spend * frequency, avg_spend * 0.25))
            customers.append({
                "CustomerID": f"C{customer_id:03d}",
                "TotalSpend": round(total_spend, 2),
                "PurchaseFrequency": frequency,
                "AverageOrderValue": round(total_spend / frequency, 2),
            })
            for _ in range(frequency):
                basket_size = int(rng.integers(1, 4))
                basket = list(rng.choice(categories, size=basket_size, replace=False, p=probs))
                # Add repeatable co-purchase patterns to make rules discoverable
                if "Electronics" in basket and rng.random() < 0.35:
                    basket.append("Home")
                if "Clothing" in basket and rng.random() < 0.30:
                    basket.append("Beauty")
                if "Groceries" in basket and rng.random() < 0.25:
                    basket.append("Beauty")
                transactions.append({
                    "TransactionID": f"T{transaction_id:04d}",
                    "CustomerID": f"C{customer_id:03d}",
                    "Items": list(dict.fromkeys(basket))
                })
                transaction_id += 1
            customer_id += 1

    customer_df = pd.DataFrame(customers)
    tx_df = pd.DataFrame(transactions)

    # Build category purchase counts per customer
    category_counts = []
    for cid in customer_df["CustomerID"]:
        items = [item for row in tx_df.loc[tx_df.CustomerID == cid, "Items"] for item in row]
        counts = {cat: items.count(cat) for cat in categories}
        counts["CustomerID"] = cid
        category_counts.append(counts)
    category_df = pd.DataFrame(category_counts)
    customer_df = customer_df.merge(category_df, on="CustomerID")
    return customer_df, tx_df, categories

customers, transactions, categories = create_sample_data()

st.sidebar.header("Dashboard settings")
k = st.sidebar.slider("Number of customer segments (K)", 3, 6, 3)
min_support = st.sidebar.slider("Minimum support", 0.01, 0.30, 0.01, 0.01)
min_confidence = st.sidebar.slider("Minimum confidence", 0.50, 1.00, 0.50, 0.05)

# ---------------- Customer clustering ----------------
feature_cols = ["TotalSpend", "PurchaseFrequency", "AverageOrderValue"] + categories
X = customers[feature_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
customers["Segment"] = kmeans.fit_predict(X_scaled).astype(str)

# PCA gives a 2D projection for visualising all clustering features
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
customers["PC1"] = coords[:, 0]
customers["PC2"] = coords[:, 1]

profile = customers.groupby("Segment")[feature_cols].mean().round(1)
profile["Customers"] = customers.groupby("Segment").size()
profile["Share (%)"] = (profile["Customers"] / len(customers) * 100).round(1)

# ---------------- Association mining ----------------
basket_lists = transactions["Items"].tolist()
te = TransactionEncoder()
encoded = te.fit(basket_lists).transform(basket_lists)
basket_df = pd.DataFrame(encoded, columns=te.columns_)

freq_items = apriori(basket_df, min_support=min_support, use_colnames=True)
if not freq_items.empty and len(freq_items) > 1:
    rules = association_rules(freq_items, metric="confidence", min_threshold=min_confidence)
    if not rules.empty:
        rules["Antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
        rules["Consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
        rules = rules.sort_values(["confidence", "lift"], ascending=False)
else:
    rules = pd.DataFrame()

# ---------------- KPI cards ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers analysed", f"{len(customers):,}")
c2.metric("Transactions analysed", f"{len(transactions):,}")
c3.metric("Customer segments", k)
c4.metric("Association rules found", len(rules))

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Customer Segments", "🧩 Segment Profiles", "🔗 Association Rules", "💡 Insights & Actions"
])

with tab1:
    st.subheader("Customer cluster scatter plot")
    st.write("Each point represents one customer. PCA reduces the customer features to two dimensions for visualisation.")
    fig = px.scatter(
        customers, x="PC1", y="PC2", color="Segment",
        hover_data=["CustomerID", "TotalSpend", "PurchaseFrequency", "AverageOrderValue"],
        title="K-Means customer segments (2D PCA view)",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("K-Means uses spend, frequency, average order value and category purchase counts. PCA is used only to display the clusters.")

with tab2:
    st.subheader("Average customer profile by segment")
    st.dataframe(profile, use_container_width=True)
    selected_metric = st.selectbox("Choose a metric to compare", feature_cols)
    bar_data = profile.reset_index()
    fig = px.bar(bar_data, x="Segment", y=selected_metric, color="Segment",
                 title=f"Average {selected_metric} by segment", text_auto=".1f")
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.bar(profile.reset_index(), x="Segment", y="Customers", color="Segment",
                  title="Number of customers in each segment", text_auto=True)
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Top product/category association rules")
    st.write("Support = how often the item combination occurs. Confidence = likelihood of the consequent when the antecedent occurs. Lift above 1 indicates a positive association.")
    if rules.empty:
        st.warning("No rules found for these settings. Try lowering minimum support or confidence.")
    else:
        display_cols = ["Antecedents", "Consequents", "support", "confidence", "lift"]
        shown = rules[display_cols].head(20).copy()
        shown[["support", "confidence", "lift"]] = shown[["support", "confidence", "lift"]].round(3)
        st.dataframe(shown, use_container_width=True)
        chart = px.bar(shown.head(10), x="confidence", y="Antecedents",
                       color="lift", orientation="h", hover_data=["Consequents", "support", "lift"],
                       title="Top 10 rules by confidence")
        st.plotly_chart(chart, use_container_width=True)
        st.download_button("Download association rules CSV",
                           rules[display_cols].to_csv(index=False),
                           file_name="association_rules.csv", mime="text/csv")

with tab4:
    st.subheader("Business insights and recommendations")
    st.markdown("""
    **How to interpret the segments:** the segment numbers are generated by K-Means and do not have a fixed meaning. Use the profile table to understand each group before naming it.
    """)
    for seg, row in profile.iterrows():
        spend = row["TotalSpend"]
        freq = row["PurchaseFrequency"]
        aov = row["AverageOrderValue"]
        top_cat = max(categories, key=lambda cat: row[cat])
        if spend >= profile["TotalSpend"].median() and freq >= profile["PurchaseFrequency"].median():
            label = "High-value frequent shoppers"
            action = "Offer a loyalty programme, early access and personalised bundles to retain these customers."
        elif spend >= profile["TotalSpend"].median():
            label = "High-spend occasional shoppers"
            action = "Use replenishment reminders, limited-time offers and cross-sell recommendations to encourage repeat visits."
        elif freq >= profile["PurchaseFrequency"].median():
            label = "Frequent value shoppers"
            action = "Promote multi-buy offers, coupons and convenient repeat-purchase bundles."
        else:
            label = "Occasional / developing shoppers"
            action = "Use welcome offers, product discovery campaigns and low-risk starter bundles."
        st.markdown(f"**Segment {seg}: {label}**")
        st.write(f"Average spend: {spend:,.1f} | Average purchase frequency: {freq:,.1f} | Average order value: {aov:,.1f} | Strongest category: {top_cat}.")
        st.write(f"Recommendation: {action}")
    st.markdown("**Association-based recommendation:** use the strongest rules in the Association Rules tab to create product bundles or place related categories near each other. Prioritise rules with confidence at least 0.50 and lift above 1.")
    if not rules.empty:
        best = rules.iloc[0]
        st.info(f"Example rule: customers buying **{best['Antecedents']}** also tend to buy **{best['Consequents']}** (support {best['support']:.2f}, confidence {best['confidence']:.2f}, lift {best['lift']:.2f}).")

st.divider()
st.caption("Academic demonstration using reproducible synthetic retail data. Replace the sample dataset with real, permissioned customer and transaction data for production use.")
