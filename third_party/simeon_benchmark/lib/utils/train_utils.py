# Curated 2026-11-24: visualization code removed; numerical methods retained.
# Derived from the supplied Simeon benchmark; original GPL-3.0 license applies.
import os
import argparse
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import silhouette_score
from lib.utils.test_utils import optimize_threshold
from lib.utils.variables import *
from models.TAE import TAE
from models.SAE import SAE

def parse_args():
    parser = argparse.ArgumentParser(description='Training mode')
    parser.add_argument('--model', help='which model to use', default='tae', type=str)
    parser.add_argument('--ts_len', help='seismic window length', default=2000, type=int)
    parser.add_argument('--batch', help='batch size used in training', default=64, type=int)
    parser.add_argument('--epochs', help='how many epochs to train', default=1, type=int)
    parser.add_argument('--loss', help='loss to use for model', default='mse', type=str)
    parser.add_argument('--layers', help='number of layers in model', default=5, type=int)
    parser.add_argument('--hidden_dim', help='dimension of first hidden dimension', default=1.0, type=float)
    parser.add_argument('--feature_dim', help='dimensions of latent (feature) space', default=96, type=int)
    parser.add_argument('--frequency_input', help='whether to use fft as input', default=False, type=bool)
    parser.add_argument('--spectral_length', help='input length of fft', default=200, type=int)
    (parser.add_argument('--final', help='whether to do inference', default=False, type=bool),)
    parser.add_argument('--binary', help='whether to perform binary classification', default=False, type=bool)
    parser.add_argument('--extract_features', help='after which epoch to extract features from test set', default=0, type=int)
    parser.add_argument('--kernel_size', help='kernel size in convolutions (tae)', default=3, type=int)
    parser.add_argument('--stride', help='stride in convolutions (tae)', default=2, type=int)
    parser.add_argument('--lr', help='learning rate of optimizer', default=0.0001, type=float)
    parser.add_argument('--kfold_cv', help='whether to perform cross-validation', default=0, type=int)
    parser.add_argument('--fold', help='which cross-validation fold to test on', default=0, type=int)
    parser.add_argument('--activation_fct', help='activation function used in model', default='relu', type=str)
    parser.add_argument('--batch_dist', help='expected portion of class 1 per mini-batch', default=0.0, type=float)
    parser.add_argument('--aug', help='whether to augment the input data', default=0, type=int)
    parser.add_argument('--data_type', help='whether to use seimic or infrasound input data', default='seismic', type=str)
    args = parser.parse_args()
    return args

class Container(object):

    def __init__(self):
        self.container = None

    def add(self, x):
        self.container = x if self.container is None else torch.cat((self.container, x), dim=0)

    def get(self):
        return self.container.cpu().detach().numpy()

def get_latent_space(model, features, labels):
    f_statistic, p_values = f_classif(features, labels)
    f_statistic = 1 / sum(f_statistic) * f_statistic
    feature_importances = [(feat_idx, f_val) for feat_idx, f_val in enumerate(f_statistic)]
    sorted_importance = sorted(feature_importances, key=lambda x: x[1], reverse=True)
    sorted_features = [importance[0] for importance in sorted_importance][:5]
    names = np.array(['m' + str(i + 1) for i in range(model.feature_dim)])[sorted_features]
    features = pd.DataFrame(features[:, sorted_features], columns=list(names))
    labels = pd.DataFrame(labels, columns=['label'])
    latent_space_data = pd.concat((features, labels), axis=1)
    return latent_space_data

def classify_features(feat, tar, val_feat, val_tar):
    standard_rf = RandomForestClassifier(n_estimators=100, criterion='gini', max_depth=10, max_features='sqrt', random_state=42, n_jobs=-1, class_weight='balanced')
    standard_rf.fit(feat, tar)
    y_hat = standard_rf.predict(val_feat)
    y_hat_val_prob = standard_rf.predict_proba(val_feat)
    feature_dim = feat.shape[-1]
    importances = list(standard_rf.feature_importances_)
    feature_idx = [i for i in range(feature_dim)]
    feature_importances = [(feature, round(importance, 4)) for feature, importance in zip(list(feature_idx), importances)]
    feature_importances = sorted(feature_importances, key=lambda x: x[1], reverse=True)
    sorted_importances = [importance[1] for importance in feature_importances]
    sorted_features = [importance[0] for importance in feature_importances]
    idxs = sorted_features[:5]
    xfi = val_feat[:, idxs]
    names = np.array(['m' + str(i + 1) for i in range(feature_dim)])[idxs]
    features_df = pd.DataFrame(xfi, columns=list(names))
    labels_df = pd.DataFrame(val_tar, columns=['label'])
    latentspace_data = pd.concat((features_df, labels_df), axis=1)
    return (latentspace_data, y_hat, y_hat_val_prob)

def reformat_clf_report(clf_report):
    metrics = {'precision': [], 'recall': [], 'f1-score': []}
    accuracy = {'accuracy': 0}
    metric_keys = [key for key, _ in metrics.items()]
    for key, value in clf_report.items():
        if type(value) is not dict:
            accuracy['accuracy'] = value
            continue
        for key in metric_keys:
            metrics[key].append(value[key])
    report = {**accuracy, **metrics}
    return report

def write_clf_metrics(report, model_name, best_threshold_roc, best_threshold_pr, roc_score, pr_score, sensitivity, specificity, gmean, s_score=0.0, epoch=0):
    new_report = reformat_clf_report(report)
    values = list()
    for key, value in new_report.items():
        if type(value) is not list:
            values += [round(value, 4)]
            continue
        values += [round(val, 4) for val in value]
    file_header = ['Model'] + ['Sensitivity'] + ['Specificity'] + ['G-Mean'] + ['Silhouette'] + ['Accuracy'] + ['Precision' for _ in range(4)] + ['Recall' for _ in range(4)] + ['f1-Score' for _ in range(4)] + ['Threshold ROC'] + ['max G-mean'] + ['Threshold PR'] + ['max F-score']
    data_header = np.array([''] + [''] + [''] + [''] + [''] + ['Average'] + 3 * ['Noise', 'Avalanche', 'Average', 'Weighted Avg'] + [''] + [''] + [''] + [''])
    row = np.array([model_name] + [round(sensitivity, 4)] + [round(specificity, 4)] + [round(gmean, 4)] + [round(s_score, 4)] + values + [round(best_threshold_roc, 4)] + [round(roc_score, 4)] + [round(best_threshold_pr, 4)] + [round(pr_score, 4)])
    row = row[np.newaxis, :]
    save_dir = PROJECT_DIRECTORY / 'results'
    if not Path.exists(save_dir):
        Path.mkdir(save_dir)
    if not Path.exists(save_dir / ('model_comparison_ep' + str(epoch) + '.csv')):
        data_header = data_header[np.newaxis, :]
        df = pd.DataFrame(data_header, columns=file_header)
    else:
        df = pd.read_csv(save_dir / ('model_comparison_ep' + str(epoch) + '.csv')).drop(columns=['Unnamed: 0'])
        df.columns = file_header
    row = pd.DataFrame(row, columns=file_header)
    df = pd.concat((df, row), axis=0)
    df = df.reset_index()
    df = df.drop(columns=['index'])
    df.to_csv(save_dir / ('model_comparison_ep' + str(epoch) + '.csv'))

def evaluate_classification(train_feat, val_feat, train_lab, val_lab, epoch, model_id, writer_dict, args):
    data_pp, y_hat, y_hat_prob = classify_features(train_feat, train_lab, val_feat, val_lab)
    pred = y_hat
    tar = val_lab
    if args.binary:
        tn, fp, fn, tp = confusion_matrix(tar, pred).ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        gmean = np.sqrt(sensitivity * specificity)
        s_score = silhouette_score(val_feat, val_lab)
        np.seterr(divide='ignore', invalid='ignore')
        th_roc, th_pr, roc_score, pr_score = optimize_threshold(y_hat_prob, val_lab, save_dir='', plot=False)
        report = classification_report(y_true=val_lab, y_pred=pred, output_dict=True)
        write_clf_metrics(report, model_id, th_roc, th_pr, roc_score, pr_score, sensitivity, specificity, gmean, s_score, epoch=epoch)

def get_model(model_name='sae'):
    if model_name == 'sae':
        model = SAE(layers=3, hidden_dim=0, feature_dim=16, activation_fct='tanh')
        path = 'models/log/SAE.pth'
    elif model_name == 'tae':
        model = TAE(kernel_size=20, stride=10, hidden_dim=1.0, feature_dim=32, activation_fct='leaky_relu')
        path = 'models/log/TAE.pth'
    else:
        model = None
        path = ''
    model.load_state_dict(torch.load(path, map_location=torch.device('cpu'))['model_state_dict'])
    model.float()
    model.eval()
    return model
