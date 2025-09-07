import numpy as np
from scipy.stats import norm
import pandas as pd
import matplotlib.pyplot as plt
from generate_synthetic_data import N_CONTROL, N_TREATMENT

PRACTICAL_SIGNIFICANCE = 0.03


# import data
def data_preparation(path='data/synthetic_data.csv'):
    np.random.seed(123)
    data = pd.read_csv(path)
    data['clicked'] = (np.random.rand(len(data)) < data['click_probability']).astype(int)
    data = data[['ad', 'clicked']]
    return data

# calculate the click through rate
def stats_summary(data):
    ctr = data.groupby('ad')['clicked'].mean().reset_index()
    ads_count = data['ad'].value_counts().reset_index()
    ads_count.columns = ['ad', 'count']
    ctr.columns = ['ad', 'click_through_rate']
    return ctr.merge(ads_count, on='ad')


# H0: A & B does not have a difference in click through rate
# H1: the click through rate of B is higher than that of A

# perform A/B test using frequentist approach
def ab_test_frequentist(data, alpha=0.05):
    summary = stats_summary(data)
    ad_A = summary[summary['ad'] == 'A']
    ad_B = summary[summary['ad'] == 'B']
    p1 = ad_A['click_through_rate'].values[0]
    p2 = ad_B['click_through_rate'].values[0]
    n1 = ad_A['count'].values[0]
    n2 = ad_B['count'].values[0]

    # pooled probability
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    # standard error
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    z_critical = norm.ppf(1 - alpha/2)
    m = z_critical * se
    ci_lower = (p2 - p1) - m
    ci_upper = (p2 - p1) + m

    return {
        'practical significance': PRACTICAL_SIGNIFICANCE,
        'ci_lower': float(round(ci_lower, 3)),
        'ci_upper': float(round(ci_upper, 3)),
        'ad_A_ctr': float(round(p1, 3)),
        'ad_B_ctr': float(round(p2, 3)),

    }


if __name__ == "__main__":
    df = data_preparation()
    result = ab_test_frequentist(df)
    print(f"Practical significance: {result['practical significance']}")
    print(f"Confidence Interval at alpha = 0.05: [{result['ci_lower']}, {result['ci_upper']}]")
    print(f"Total clicks: {result['ad_A_ctr']*N_CONTROL + result['ad_B_ctr']*N_TREATMENT}")
    print(f"CTR for A: {result['ad_A_ctr']}, CTR for B: {result['ad_B_ctr']}")
    print(f"Times each ad assigned [{N_CONTROL},{N_TREATMENT}]")

