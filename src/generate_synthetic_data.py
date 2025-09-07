import numpy as np
import pandas as pd

# set sample size, number of candidates
N = 20000
N_CONTROL = 10000
N_TREATMENT = 10000
ADS = ["A", "B"]

# Expanded voter demographic bins and values
AGE_BINS = {"18-24":0.12, "25-34":0.18, "35-44":0.18, "45-54":0.18, "55-64":0.17, "65+":0.17}
RACES = {"White":0.60, "Black or African American":0.13, "Asian":0.06, "Hispanic or Latino":0.16, "Native American":0.02, "Pacific Islander":0.01, "Other":0.02}
INCOME_BINS = {"<25k":0.15, "25k-50k":0.25, "50k-75k":0.22, "75k-100k":0.18, "100k-150k":0.12, ">150k":0.08}
PARTIES = {"Democrat":0.35, "Republican":0.30, "Independent":0.25, "Libertarian":0.04, "Green":0.03, "Other":0.03}
EDUCATION_LEVELS = {"High School":0.30, "Some College":0.25, "Associate Degree":0.10, "Bachelor's Degree":0.25, "Graduate Degree":0.10}
GENDERS = {"Male":0.48, "Female":0.50, "Non-binary":0.01, "Other":0.01}
REGIONS = {"Northeast":0.18, "Midwest":0.22, "South":0.37, "West":0.23}
URBANICITY = {"Urban":0.30, "Suburban":0.50, "Rural":0.20}
MARITAL_STATUS = {"Single":0.35, "Married":0.50, "Divorced":0.10, "Widowed":0.05}
EMPLOYMENT_STATUS = {"Employed":0.60, "Unemployed":0.08, "Retired":0.22, "Student":0.10}


def sample_single_demographics():
    age = np.random.choice(list(AGE_BINS.keys()), p=list(AGE_BINS.values()))
    race = np.random.choice(list(RACES.keys()), p=list(RACES.values()))
    income = np.random.choice(list(INCOME_BINS.keys()), p=list(INCOME_BINS.values()))
    party = np.random.choice(list(PARTIES.keys()), p=list(PARTIES.values()))
    education = np.random.choice(list(EDUCATION_LEVELS.keys()), p=list(EDUCATION_LEVELS.values()))
    gender = np.random.choice(list(GENDERS.keys()), p=list(GENDERS.values()))
    region = np.random.choice(list(REGIONS.keys()), p=list(REGIONS.values()))
    urbanicity = np.random.choice(list(URBANICITY.keys()), p=list(URBANICITY.values()))
    marital_status = np.random.choice(list(MARITAL_STATUS.keys()), p=list(MARITAL_STATUS.values()))
    employment_status = np.random.choice(list(EMPLOYMENT_STATUS.keys()), p=list(EMPLOYMENT_STATUS.values()))
    return (age, race, income, party, education, gender, region, urbanicity, marital_status, employment_status)

def sample_demographics(n):
    np.random.seed(42)
    ages = np.random.choice(list(AGE_BINS.keys()), n, p=list(AGE_BINS.values()))
    races = np.random.choice(list(RACES.keys()), n, p=list(RACES.values()))
    incomes = np.random.choice(list(INCOME_BINS.keys()), n, p=list(INCOME_BINS.values()))
    parties = np.random.choice(list(PARTIES.keys()), n, p=list(PARTIES.values()))
    educations = np.random.choice(list(EDUCATION_LEVELS.keys()), n, p=list(EDUCATION_LEVELS.values()))
    genders = np.random.choice(list(GENDERS.keys()), n, p=list(GENDERS.values()))
    regions = np.random.choice(list(REGIONS.keys()), n, p=list(REGIONS.values()))
    urbanicity = np.random.choice(list(URBANICITY.keys()), n, p=list(URBANICITY.values()))
    marital_status = np.random.choice(list(MARITAL_STATUS.keys()), n, p=list(MARITAL_STATUS.values()))
    employment_status = np.random.choice(list(EMPLOYMENT_STATUS.keys()), n, p=list(EMPLOYMENT_STATUS.values()))
    return (ages, races, incomes, parties, educations, genders, regions, urbanicity, marital_status, employment_status)

def get_candidate(attribute_list):
    candidate = {
        'age_bin': str(attribute_list[0]),
        'race': str(attribute_list[1]),
        'income_bin': str(attribute_list[2]),
        'party': str(attribute_list[3]),
        'education': str(attribute_list[4]),
        'gender': str(attribute_list[5]),
        'region': str(attribute_list[6]),
        'urbanicity': str(attribute_list[7]),
        'marital_status': str(attribute_list[8]),
        'employment_status': str(attribute_list[9])
    }
    return candidate

def get_click_probability_A(candidate):
    base_ctr = 0.20
    effects = {
        'age_bin': {"18-24": 0.04, "25-34": 0.04},
        'race': {"White": 0.02},
        'income_bin': {"<25k": 0.01, "25k-50k": 0.01, "50k-75k": 0.01},
        'party': {"Democrat": 0.01, "Independent": 0.01},
        'education': {"Bachelor's Degree": 0.01, "Graduate Degree": 0.01},
        'gender': {"Female": 0.005},
        'region': {"Northeast": 0.005, "West": 0.005},
        'urbanicity': {"Urban": 0.01},
        'marital_status': {"Single": 0.005},
        'employment_status': {"Student": 0.01}
    }
    penalties = {
        'age_bin': {"35-44": -0.03, "45-54": -0.03, "55-64": -0.03, "65+": -0.03},
        'race': {"Black or African American": -0.01, "Asian": -0.01, "Hispanic or Latino": -0.01, "Native American": -0.01, "Pacific Islander": -0.01, "Other": -0.01},
        'income_bin': {"75k-100k": -0.005, "100k-150k": -0.005, ">150k": -0.005},
        'party': {"Republican": -0.005, "Libertarian": -0.005, "Green": -0.005, "Other": -0.005},
        'education': {"High School": -0.005, "Some College": -0.005, "Associate Degree": -0.005},
        'gender': {"Male": -0.002, "Non-binary": -0.002, "Other": -0.002},
        'region': {"Midwest": -0.002, "South": -0.002},
        'urbanicity': {"Suburban": -0.005, "Rural": -0.005},
        'marital_status': {"Married": -0.002, "Divorced": -0.002, "Widowed": -0.002},
        'employment_status': {"Employed": -0.005, "Unemployed": -0.005, "Retired": -0.005}
    }
    for feature, effect_dict in effects.items():
        base_ctr += effect_dict.get(candidate[feature], 0)
    for feature, penalty_dict in penalties.items():
        base_ctr += penalty_dict.get(candidate[feature], 0)
    # Clamp probability to less than 50%
    return round(min(max(base_ctr, 0.01), 0.499), 3)


def get_click_probability_B(candidate):
    base_ctr = 0.20
    effects = {
        'age_bin': {"35-44": 0.03, "45-54": 0.03, "55-64": 0.03, "65+": 0.03},
        'race': {"Black or African American": 0.05, "Asian": 0.05, "Hispanic or Latino": 0.05, "Native American": 0.05, "Pacific Islander": 0.02, "Other": 0.02},
        'income_bin': {"100k-150k": 0.05, ">150k": 0.05},
        'party': {"Republican": 0.01, "Libertarian": 0.01, "Green": 0.01},
        'education': {"High School": 0.01, "Some College": 0.01, "Associate Degree": 0.01},
        'gender': {"Male": 0.005},
        'region': {"South": 0.005, "Midwest": 0.005},
        'urbanicity': {"Suburban": 0.01, "Rural": 0.01},
        'marital_status': {"Married": 0.01, "Divorced": 0.005, "Widowed": 0.005},
        'employment_status': {"Retired": 0.01}
    }
    penalties = {
        'age_bin': {"18-24": -0.01, "25-34": -0.01},
        'race': {"White": -0.01},
        'income_bin': {"<25k": -0.005, "25k-50k": -0.005, "50k-75k": -0.005, "75k-100k": -0.005},
        'party': {"Democrat": -0.005, "Independent": -0.005, "Other": -0.005},
        'education': {"Bachelor's Degree": -0.005, "Graduate Degree": -0.005},
        'gender': {"Female": -0.002, "Non-binary": -0.002, "Other": -0.002},
        'region': {"Northeast": -0.002, "West": -0.002},
        'urbanicity': {"Urban": -0.005},
        'marital_status': {"Single": -0.002},
        'employment_status': {"Employed": -0.005, "Unemployed": -0.005, "Student": -0.005}
    }
    for feature, effect_dict in effects.items():
        base_ctr += effect_dict.get(candidate[feature], 0)
    for feature, penalty_dict in penalties.items():
        base_ctr += penalty_dict.get(candidate[feature], 0)
    # Clamp probability to less than 50%
    return round(min(max(base_ctr, 0.01), 0.499), 3)



def generate_candidates_traditional(N=N):
    ages, races, incomes, parties, educations, genders, regions, urbanicity, marital_status, employment_status = sample_demographics(N)
    # randomly assign ads A and B to them
    print(N_CONTROL/N, N_TREATMENT/N)
    ads = np.random.choice(ADS, N, p=[N_CONTROL/N, N_TREATMENT/N])
    # based on demographics and ad, get click probabilities
    click_probabilities = []
    for i in range(N):
        candidate = {
            'age_bin': str(ages[i]),
            'race': str(races[i]),
            'income_bin': str(incomes[i]),
            'party': str(parties[i]),
            'education': str(educations[i]),
            'gender': str(genders[i]),
            'region': str(regions[i]),
            'urbanicity': str(urbanicity[i]),
            'marital_status': str(marital_status[i]),
            'employment_status': str(employment_status[i])
        }
        click_prob = get_click_probability_A(candidate) if ads[i] == 'A' else get_click_probability_B(candidate)
        click_probabilities.append(click_prob)

        # now combine the demographics, click probabilities and ad into a dataframe
    data = pd.DataFrame({
        'age_bin': ages,
        'race': races,
        'income_bin': incomes,
        'party': parties,
        'education': educations,
        'gender': genders,
        'region': regions,
        'urbanicity': urbanicity,
        'marital_status': marital_status,
        'employment_status': employment_status,
        'ad': ads,
        'click_probability': click_probabilities
    })
    return data


# now run the experiment, put the generated data into a csv file
if __name__ == "__main__":
    df = generate_candidates_traditional(N=N)
    df.to_csv("data/synthetic_data.csv", index=False)