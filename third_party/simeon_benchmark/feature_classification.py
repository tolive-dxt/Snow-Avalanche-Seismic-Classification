# Curated 2026-11-24: visualization code removed; numerical methods retained.
# Derived from the supplied Simeon benchmark; original GPL-3.0 license applies.
import argparse
import pandas as pd
import os
from lib.utils.variables import *
from models.Random_Forests import get_random_forest
from lib.utils.test_utils import save_analysis, ensemble_predictions, get_features
from sklearn.metrics import calinski_harabasz_score, silhouette_score

def save_results(predictions, clustering_metrics, settings, save_dir):
    model_id = settings['model_id']
    predictions.to_csv(save_dir / 'predictions.csv')
    save_analysis(save_dir, model_id, y_true=list(predictions['Ytrue']), y_hat=list(predictions['Yhat']), clustering_metrics=clustering_metrics, split='val', binary=settings['binary'])
    n_win = 2
    df_over_sensors, df_final = ensemble_predictions(predictions, n_win=n_win)
    aggregation_dfs = {'sens': df_over_sensors, 'fin': df_final}
    aggregation_methods = ['mean_maj', 'consecutive_' + str(n_win)]
    for name, aggregation_df in aggregation_dfs.items():
        aggregation_df.to_csv(save_dir / (name + '_predictions.csv'))
        for agg_method in aggregation_methods:
            if 'consecutive' in agg_method and name == 'sens':
                continue
            save_analysis(save_dir, model_id, y_true=list(aggregation_df['Ytrue']), y_hat=list(aggregation_df[agg_method]), split=name + '_' + agg_method, binary=settings['binary'])

def classify_features(model_name):
    settings = {'data_type': 'seismic', 'binary': True, 'latex_str': False}
    project_dir = PROJECT_DIRECTORY
    features_dir = DATA_DIRECTORY / 'features_archive'
    settings['model_id'] = model_name
    save_dir = project_dir / 'results' / 'classification' / model_name
    if not Path.exists(save_dir):
        Path.mkdir(save_dir, parents=True)
    features = get_features(features_dir, model=model_name)
    feature_columns = features['names']
    random_forest, _ = get_random_forest(model=model_name)
    random_forest.fit(features['train'][feature_columns], features['train']['label'])
    importances = list(random_forest.feature_importances_)
    feature_importances = [(feature, round(importance, 4)) for feature, importance in zip(list(features['train'][feature_columns]), importances)]
    feature_importances = sorted(feature_importances, key=lambda x: x[1], reverse=True)
    sorted_features = [importance[0] for importance in feature_importances]
    filename = 'latent_space'
    latentspace_labels = features['test'][['av_score', 'eq_score']].apply(lambda x: 1 if x[0] >= 2.0 else 2 if x[1] >= 2.0 else 0, axis=1)
    true_labels = features['test']['label']
    y_hat_val = random_forest.predict(features['test'][feature_columns])
    y_hat_val_prob = random_forest.predict_proba(features['test'][feature_columns])
    s_score = silhouette_score(features['test'][feature_columns], true_labels)
    ch_score = calinski_harabasz_score(features['test'][feature_columns], true_labels)
    clustering_metrics = {'silhouette': s_score, 'chi': ch_score}
    probabilities = ['P_noise', 'P_av']
    p_agg = dict(zip(probabilities, [y_hat_val_prob[:, i] for i in range(len(probabilities))]))
    pred_df = pd.DataFrame({**{'Event_id': features['test']['Event_id'], 'Component': features['test']['Component'], 'initial_time': features['test']['initial_time'], 'av_score': features['test']['av_score'], 'eq_score': features['test']['eq_score'], 'Ytrue': true_labels, 'Yhat': y_hat_val}, **p_agg})
    save_results(pred_df, clustering_metrics, settings, save_dir)

def main():
    parser = argparse.ArgumentParser(description='Classify Features')
    parser.add_argument('--model', help='which model features to classify', default='engineered', type=str)
    args = parser.parse_args()
    classify_features(args.model)
if __name__ == '__main__':
    main()
