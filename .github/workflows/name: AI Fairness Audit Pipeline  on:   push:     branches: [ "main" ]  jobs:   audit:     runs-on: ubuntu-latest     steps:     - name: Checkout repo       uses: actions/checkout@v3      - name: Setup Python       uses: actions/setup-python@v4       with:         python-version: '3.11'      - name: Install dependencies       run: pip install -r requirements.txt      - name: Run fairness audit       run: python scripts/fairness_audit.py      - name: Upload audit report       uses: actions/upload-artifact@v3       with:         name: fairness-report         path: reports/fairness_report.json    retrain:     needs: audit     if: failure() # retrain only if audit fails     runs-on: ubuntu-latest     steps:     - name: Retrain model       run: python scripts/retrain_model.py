import pandas as pd
from sklearn.metrics import confusion_matrix

def fairness_audit(y_true, y_pred, sensitive_attr):
    df = pd.DataFrame({'true': y_true, 'pred': y_pred, 'group': sensitive_attr})
    groups = df['group'].unique()
    results = {}
    for g in groups:
        subset = df[df['group'] == g]
        tn, fp, fn, tp = confusion_matrix(subset['true'], subset['pred']).ravel()
        results[g] = {
            'TPR': tp / (tp + fn),
            'FPR': fp / (fp + tn)
        }
    return results

# Example usage
audit = fairness_audit(y_true, y_pred, sensitive_attr)
print(audit)
