# Customer Segmentation with RFM Analysis and K-Means

Segmenting 4,338 customers of a UK-based online retailer into four behavioural groups using **Recency, Frequency, Monetary (RFM)** features and **K-Means clustering**, then recommending a marketing action for each segment.

> Level 1 · Task 2 of the Data Analytics series

## Key Findings

- **Champions are 16.4% of customers but generate 64.9% of revenue.**
- **Lapsed, low-value customers are the largest group (37.4%) but bring in only 6.2% of revenue.**
- K = 4 gives four distinct, actionable segments. It scores the same as K = 3 on silhouette and beats hierarchical clustering.

## Dataset

[Online Retail dataset](https://www.kaggle.com/datasets/vijayuv/onlineretail) (Kaggle, originally from [UCI](https://archive.ics.uci.edu/dataset/352/online+retail)).

| Item | Value |
|---|---|
| Raw rows | 541,909 |
| Rows after cleaning | 392,692 |
| Customers analysed | 4,338 |
| Invoices analysed | 18,532 |
| Date range | 2010-12-01 to 2011-12-09 |

The CSV is not included in this repo. Download `OnlineRetail.csv` from Kaggle and place it next to the notebook.

## Methodology

1. **Clean the data**: remove duplicates (5,268), rows with null `CustomerID` (25.16% of rows), cancelled invoices (`InvoiceNo` starting with `C`), and rows with non-positive `Quantity` or `UnitPrice`.
2. **Customer metrics**: average purchase value, purchase frequency and customer lifetime value (CLV = total spend).
3. **RFM features**: Recency is days since last purchase, measured from a snapshot date of 2011-12-10. Frequency is the number of distinct invoices. Monetary is total spend.
4. **Scale**: apply `log1p` to tame heavy right skew, then `StandardScaler`.
5. **Choose K**: Elbow Method, with silhouette score as a second check.
6. **Cluster**: K-Means with `K=4`, `random_state=42`, `n_init=10`.
7. **Validate**: compared against Agglomerative (Ward) clustering.
8. **Profile and recommend**: cluster means, share of customers vs revenue, and a marketing action per segment.

### Summary statistics

| Metric | Mean | Median |
|---|---|---|
| Average purchase value (per invoice) | 479.56 | 302.58 |
| Purchase frequency (invoices per customer) | 4.27 | 2.00 |
| Customer lifetime value (total spend) | 2,048.69 | 668.57 |

The mean is far above the median on every metric, so a small number of big spenders pull the averages up. This is why a log transform is needed before clustering.

![Distributions](C:\PyProjects\practicedata\internship\oasis_eda\customer segmentation/01_clv_freq_aov_distributions.png)

## Choosing K

![Elbow](C:\PyProjects\practicedata\internship\oasis_eda\customer segmentation/03_elbow.png)

The elbow curve drops steeply to K = 2 and flattens after K = 4.

| K | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0.433 | 0.337 | 0.338 | 0.316 | 0.312 |

K = 2 scores highest but only separates active from inactive customers, which is too coarse for targeted marketing. K = 3 and K = 4 score almost the same, so **K = 4** adds an extra useful segment at no statistical cost. Hierarchical clustering with 4 clusters scored 0.280, below K-Means at 0.338.

![Silhouette](C:\PyProjects\practicedata\internship\oasis_eda\customer segmentation/04_silhouette.png)

## Results

![Cluster scatter plots](C:\PyProjects\practicedata\internship\oasis_eda\customer segmentation/06_cluster_scatter.png)

### Cluster profile

| Cluster | Segment | Customers | % Customers | Avg Recency (days) | Avg Frequency | Avg Monetary | % Revenue |
|---|---|---|---|---|---|---|---|
| 0 | **Champions** | 713 | 16.4% | 12.2 | 13.8 | 8,088.0 | 64.9% |
| 3 | **Loyal / Potential Loyalists** | 1,166 | 26.9% | 71.6 | 4.1 | 1,801.8 | 23.6% |
| 2 | **Recent Low-Spend** | 837 | 19.3% | 17.7 | 2.2 | 557.3 | 5.2% |
| 1 | **Lapsed / Low Value** | 1,622 | 37.4% | 181.5 | 1.3 | 341.0 | 6.2% |

![Heatmap](C:\PyProjects\practicedata\internship\oasis_eda\customer segmentation/07_cluster_heatmap.png)

![Customers per cluster](C:\PyProjects\practicedata\internship\oasis_eda\customer segmentation/08_customers_per_cluster.png)

## Recommended Marketing Actions

| Segment | What the data shows | Recommended action |
|---|---|---|
| **Champions** | Bought very recently, buy often, highest spend | Loyalty rewards, early access to new products, referral programme |
| **Loyal / Potential Loyalists** | Regular, mid-value, moderately recent | Cross-sell, product bundles, membership offers to lift frequency |
| **Recent Low-Spend** | Bought recently but only once or twice, small baskets | Welcome series, second-purchase incentives, personalised recommendations to build a repeat habit |
| **Lapsed / Low Value** | Long inactive, low frequency, low spend | Low-cost automated reactivation emails; do not over-invest |

## Limitations

- K-Means assumes roughly spherical clusters and is sensitive to outliers. The log transform reduces, but does not remove, this effect.
- Cluster numbers can change between runs or library versions, so identify segments by their RFM profile, not by cluster ID.
- The data covers one year from one retailer, with no seasonality adjustment.

## Tech Stack

Python, pandas, NumPy, scikit-learn (`KMeans`, `StandardScaler`, `AgglomerativeClustering`), SciPy, matplotlib, seaborn, Jupyter Notebook.

## How to Run

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install pandas numpy scikit-learn scipy matplotlib seaborn jupyter
# place OnlineRetail.csv in this folder, then:
jupyter notebook DataAnalytics-L1-CustomerSegmentation.ipynb
```

The notebook writes the segmented customers to `customer_segments.csv`.

## Repository Structure

```
├── DataAnalytics-L1-CustomerSegmentation.ipynb
├── README.md
├── images/              # plots used in this README
├── OnlineRetail.csv     # download from Kaggle (not included)
└── customer_segments.csv  # generated output
```
