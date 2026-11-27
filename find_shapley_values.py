import math
import numpy as np
import pandas as pd
#------------------------------
# Computing Shapley values of the features for the outcome (Satisfied/Violated) of a constraint.
def conditional_shapley_with_binning(
    df,
    target_col="Outcome",
    num_bins=5,
    alpha=1.0
):
    """Exact conditional Shapley values of all features for the outcome in target_col.

    The value of a coalition S is the information (in bits) that the features in S give about the
    outcome, estimated out of sample:

        v(S) = average log loss of the prior  -  average leave-one-out log loss given S

    Every case is predicted from the OTHER cases of its group in S (Laplace smoothing towards the
    prior with weight alpha). Splitting the cases into many small groups therefore gives no gain,
    so features without a relation to the outcome (distractors) do not receive credit for
    overfitting. Cases with a missing value in S are predicted by the prior.

    A coalition can always ignore a feature, so the value of S is at least the value of each of its
    subsets: v(S) = max over T subset of S of v(T).

    The Shapley values add up to v(all features), the information all features together give about
    the outcome. Dividing them by the entropy of the outcome gives the share of the outcome
    uncertainty explained by each feature. The values do not depend on which outcome is called
    the target, so they explain satisfied and violated cases alike.

    The number of coalitions is 2^n, so drop irrelevant columns before calling this function.
    Returns (shapley values, entropy of the outcome in bits).
    """
    # Step 1: Identify features
    features = [c for c in df.columns if c != target_col]
    n = len(features)
    if n > 15:
        print(f"Warning: {n} features require {2**n} coalitions. Consider adding irrelevant columns to the constraints file.")

    # Step 2: Encode each feature as integers (missing = -1); numeric columns are binned first
    codes = []
    for col in features:
        values = df[col]
        if pd.api.types.is_numeric_dtype(values):
            values = pd.qcut(values, q=num_bins, duplicates="drop")
        codes.append(pd.factorize(values)[0].astype(np.int64))
    target = pd.factorize(df[target_col])[0].astype(np.int64)
    num_classes = int(target.max()) + 1 if len(target) else 0
    num_cases = len(target)
    if num_cases < 2 or num_classes < 2:
        return {feature: 0.0 for feature in features}, 0.0

    prior = np.bincount(target, minlength=num_classes) / num_cases
    outcome_entropy = float(-(prior * np.log2(prior)).sum())
    prior_loss = -np.log2(prior[target])          # log loss of every case without any feature
    total_prior_loss = prior_loss.sum()

    def coalition_value(groups, rows):
        """Information in bits that a grouping of the rows gives about the outcome."""
        y = target[rows]
        counts = np.bincount(groups * num_classes + y, minlength=(groups.max() + 1) * num_classes)
        counts = counts.reshape(-1, num_classes)
        same_class = counts[groups, y] - 1        # other cases of the group with the same outcome
        others = counts.sum(axis=1)[groups] - 1   # other cases of the group
        probability = (same_class + alpha * prior[y]) / (others + alpha)
        loss = -np.log2(probability).sum() + (total_prior_loss - prior_loss[rows].sum())
        return (total_prior_loss - loss) / num_cases

    # Step 3: Compute the value of every coalition. Bit i of the index says whether feature i is
    # included. Groups of a coalition are refined from the groups of a smaller coalition.
    values = np.zeros(2 ** n)

    def visit(start, mask, groups, rows):
        for i in range(start, n):
            keep = codes[i][rows] >= 0
            sub_rows = rows[keep]
            sub_mask = mask | (1 << i)
            if len(sub_rows) == 0:
                continue  # no group is observed, so the coalition gives no information
            feature_codes = codes[i][sub_rows]
            combined = groups[keep] * (feature_codes.max() + 1) + feature_codes
            sub_groups = pd.factorize(combined)[0]
            values[sub_mask] = coalition_value(sub_groups, sub_rows)
            visit(i + 1, sub_mask, sub_groups, sub_rows)

    visit(0, 0, np.zeros(num_cases, dtype=np.int64), np.arange(num_cases))

    # A coalition is worth at least as much as its best subset (it can ignore a feature)
    masks = np.arange(2 ** n)
    for i in range(n):
        with_i = masks[(masks >> i) & 1 == 1]
        values[with_i] = np.maximum(values[with_i], values[with_i ^ (1 << i)])

    # Step 4: Compute Shapley values
    weights = np.array([
        math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)
    ])
    sizes = np.zeros(2 ** n, dtype=np.int64)
    for i in range(n):
        sizes += (masks >> i) & 1

    shapley = {}
    for i, feature in enumerate(features):
        without = masks[(masks >> i) & 1 == 0]
        marginal = values[without | (1 << i)] - values[without]
        shapley[feature] = float((weights[sizes[without]] * marginal).sum())

    return shapley, outcome_entropy
#------------------------------
