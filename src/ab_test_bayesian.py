import numpy as np
from scipy.stats import beta
import matplotlib.pyplot as plt
from generate_synthetic_data import sample_single_demographics, get_candidate, get_click_probability_A, get_click_probability_B


NUM_TRIALS = 20000
ADS = ['A', 'B']

class Ads:
    def __init__ (self, ads):
        self.ads = ads
        self.alpha = 1
        self.beta = 1
        self.N = 0

    def sample(self):
        return np.random.beta(self.alpha, self.beta)
    
    def update(self, click):
        if click==1:
            self.alpha += 1
        else:
            self.beta += 1
        self.N += 1


def assign_ads_thompson_sampling():
    ads = [Ads('A'), Ads('B')]
    rewards = np.zeros(NUM_TRIALS)
    ad_assignments = np.zeros(NUM_TRIALS, dtype='int')

    for i in range(NUM_TRIALS):
        candidate = get_candidate(sample_single_demographics())
        samples = [ad.sample() for ad in ads]
        chosen_ad = np.argmax(samples)

        ad_assignments[i] = chosen_ad

        click_prob = get_click_probability_A(candidate) if chosen_ad == 0 else get_click_probability_B(candidate)

        rewards[i] = 1 if np.random.rand() < click_prob else 0

        ads[chosen_ad].update(rewards[i])

    # Reporting (optional)
    print("Total clicks:", rewards.sum())
    print("Overall CTR:", rewards.mean())
    print("Times each ad assigned:", [ad.N for ad in ads])

if __name__ == "__main__":
    assign_ads_thompson_sampling()
