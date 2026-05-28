# EDA
#=================================================================
import numpy as np
import pandas as pd
import matplotlib.style
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import shap

# 데이터셋 원본 로드 (한 번만 수행)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# EDA (탐색적 데이터 분석) 과정
print(" [EDA 결과] 데이터 품질 및 기초 분석")
print("\n1. 결측치 비율 분석 (상위 변수):")
missing_info = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']].isnull().sum()
missing_percent = (missing_info / len(df)) * 100
missing_df = pd.DataFrame({'Missing Values': missing_info, 'Percentage (%)': missing_percent})
print(missing_df[missing_df['Missing Values'] > 0])

print("\n2. 타겟 변수(Survived) 분포:")
target_counts = df['Survived'].value_counts()
target_percent = df['Survived'].value_counts(normalize=True) * 100
for idx, count in target_counts.items():
    print(f"   Survived={idx}: {count}명 ({target_percent[idx]:.2f}%)")

print("\n3. 주요 수치형 변수 요약 통계량 (이상치 확인):")
print(df[['Age', 'Fare', 'SibSp', 'Parch']].describe())
print("-" * 50)

# 시각화 스타일 테마 설정 (버전 호환)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# 생존자/사망자 분포
sns.countplot(x='Survived', data=df, ax=axes[0, 0], palette='Set2', hue='Survived', legend=False)
axes[0, 0].set_title('Distribution of Target (Survived)', fontsize=12)
axes[0, 0].set_xticklabels(['Deceased (0)', 'Survived (1)'])

# 나이대 분포
sns.histplot(x='Age', data=df, kde=True, ax=axes[0, 1], color='skyblue', bins=30)
axes[0, 1].set_title('Age Distribution', fontsize=12)

# 객실 등급별 운임 이상치 분포
sns.boxplot(x='Pclass', y='Fare', data=df, ax=axes[1, 0], palette='Pastel1', hue='Pclass', legend=False)
axes[1, 0].set_title('Fare Outliers by Pclass', fontsize=12)

# 성별에 따른 생존율 분포
sns.barplot(x='Sex', y='Survived', data=df, ax=axes[1, 1], palette='pastel', errorbar=None, hue='Sex', legend=False)
axes[1, 1].set_title('Survival Rate by Sex', fontsize=12)
axes[1, 1].set_ylabel('Survival Rate')
plt.tight_layout()
plt.show()

# 변수 간 상관관계 Heatmap 분석
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5) 
plt.title('Correlation Matrix Heatmap', fontsize=14)
plt.show()




#=======================================================================
# Feature Engineering 
#=======================================================================
# EDA 분석 결과를 토대로 인사이트를 반영한 공식 파생 변수 생성      3-4. 파생 변수 생성
df['Age_Group'] = pd.cut(df['Age'].fillna(df['Age'].median()), bins=[0, 12, 19, 35, 60, 100], labels=['Child', 'Teenager', 'Young_Adult', 'Adult', 'Senior']).astype(str)
df['Family_Size'] = df['SibSp'] + df['Parch'] + 1
df['Fare_Per_Person'] = df['Fare'] / df['Family_Size']
df['Total_Charges_Ratio'] = df['Fare'] / (df['Pclass'] + 1)

# 모델 학습에 사용할 최종 특징 변수(X)와 타겟 변수(y) 정의 및 들여쓰기 교정
feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Age_Group', 'Family_Size', 'Fare_Per_Person', 'Total_Charges_Ratio']
X = df[feature_cols].copy()
y = df['Survived'].copy()



#======================================================================
# 모델 학습 과정
#======================================================================


# 데이터 분할 및 기본 실험
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
results = {}

num_cols = ['Age', 'SibSp', 'Parch', 'Fare', 'Family_Size', 'Fare_Per_Person', 'Total_Charges_Ratio']
cat_cols = ['Sex', 'Embarked', 'Age_Group']

# [Exp-1]
X_tr, X_te = X_train.copy(), X_test.copy()
for col in num_cols:
    mean_val = X_tr[col].mean()         # 3-1 결측치 처리 비교(1) Mean
    X_tr[col] = X_tr[col].fillna(mean_val)     # 빈칸을 평균값으로 대체
    X_te[col] = X_te[col].fillna(mean_val)
for col in cat_cols:
    freq_val = X_tr[col].mode()[0]
    X_tr[col] = X_tr[col].fillna(freq_val)
    X_te[col] = X_te[col].fillna(freq_val)
X_tr = pd.get_dummies(X_tr, columns=cat_cols)     # 3-2 범주형 인코딩 비교(1) One-Hot Encoding
X_te = pd.get_dummies(X_te, columns=cat_cols)
X_tr, X_te = X_tr.align(X_te, join='left', axis=1, fill_value=0)
scaler = StandardScaler()                         # 3-3 스케일링 비교(1) 
X_tr_scaled = scaler.fit_transform(X_tr)
X_te_scaled = scaler.transform(X_te)
rf_exp1 = RandomForestClassifier(random_state=42)     # 5. 모델 학습 및 평가(1) Random Forest
rf_exp1.fit(X_tr_scaled, y_train)
preds = rf_exp1.predict(X_te_scaled)
probs = rf_exp1.predict_proba(X_te_scaled)[:, 1]
results['Exp-1'] = {                                 # 평가지표 산출 및 비교(Classification)
    'Accuracy': accuracy_score(y_test, preds), 'Precision': precision_score(y_test, preds),
    'Recall': recall_score(y_test, preds), 'F1-score': f1_score(y_test, preds), 'ROC-AUC': roc_auc_score(y_test, probs)}

# [Exp-2]
X_tr, X_te = X_train.copy(), X_test.copy()
for col in num_cols:
    median_val = X_tr[col].median()          # 3-1 결측치 처리 비교(2) Median
    X_tr[col] = X_tr[col].fillna(median_val)
    X_te[col] = X_te[col].fillna(median_val)
for col in cat_cols:
    freq_val = X_tr[col].mode()[0]
    X_tr[col] = X_tr[col].fillna(freq_val)
    X_te[col] = X_te[col].fillna(freq_val)
for col in cat_cols:
    le = LabelEncoder()
    X_tr[col] = le.fit_transform(X_tr[col].astype(str))
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    X_te[col] = X_te[col].map(mapping).fillna(-1).astype(int)   # 3-2 범주형 인코딩 비교(2) Label Encoding
scaler = MinMaxScaler()                               # 3-3 스케일링 비교(2)
X_tr_scaled = scaler.fit_transform(X_tr)
X_te_scaled = scaler.transform(X_te)
selector = SelectKBest(score_func=f_classif, k=5)              # 4 변수 선택(1) SelectKBest
X_tr_sel = selector.fit_transform(X_tr_scaled, y_train)
X_te_sel = selector.transform(X_te_scaled)
rf_exp2 = RandomForestClassifier(random_state=42)         # 5. Random Forest
rf_exp2.fit(X_tr_sel, y_train)
preds = rf_exp2.predict(X_te_sel)
probs = rf_exp2.predict_proba(X_te_sel)[:, 1]
results['Exp-2'] = {                                        # 평가지표 산출 및 비교(Classification)
    'Accuracy': accuracy_score(y_test, preds), 'Precision': precision_score(y_test, preds),
    'Recall': recall_score(y_test, preds), 'F1-score': f1_score(y_test, preds), 'ROC-AUC': roc_auc_score(y_test, probs)}

# [Exp-3]
X_tr, X_te = X_train.copy(), X_test.copy()
for col in num_cols + cat_cols:
    mode_val = X_tr[col].mode()[0]        # 빈칸 최빈값으로 대체
    X_tr[col] = X_tr[col].fillna(mode_val)
    X_te[col] = X_te[col].fillna(mode_val)
X_tr = pd.get_dummies(X_tr, columns=cat_cols)      # 3-2 범주형 인코딩 비교 One-Hot Encoding
X_te = pd.get_dummies(X_te, columns=cat_cols)
X_tr, X_te = X_tr.align(X_te, join='left', axis=1, fill_value=0)
scaler = RobustScaler()                          # 3-3 스케일링 비교(3)
X_tr_scaled = scaler.fit_transform(X_tr)
X_te_scaled = scaler.transform(X_te)
rf_selector = RandomForestClassifier(random_state=42)        # 4 변수 선택(2) Random Forest Feature Importance
rf_selector.fit(X_tr_scaled, y_train)
importances = rf_selector.feature_importances_
indices = np.argsort(importances)[::-1][:7]
X_tr_sel = X_tr_scaled[:, indices]
X_te_sel = X_te_scaled[:, indices]
rf_exp3 = RandomForestClassifier(random_state=42)          # 5. Random Forest
rf_exp3.fit(X_tr_sel, y_train)
preds = rf_exp3.predict(X_te_sel)
probs = rf_exp3.predict_proba(X_te_sel)[:, 1]
results['Exp-3'] = {                                      # 평가지표 산출 및 비교(Classification)
    'Accuracy': accuracy_score(y_test, preds), 'Precision': precision_score(y_test, preds),
    'Recall': recall_score(y_test, preds), 'F1-score': f1_score(y_test, preds), 'ROC-AUC': roc_auc_score(y_test, probs)}

# Pipeline 객체 활용 전처리 구조화
numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')),('scaler', RobustScaler())])
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')),('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])       # 최빈값 대체, One-Hot Encoding
preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, num_cols),('cat', categorical_transformer, cat_cols)])
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('selector', SelectKBest(score_func=f_classif, k=7)),
    ('classifier', RandomForestClassifier(random_state=42))])

# GridSearchCV 최적 하이퍼파라미터 튜닝
param_grid = {
'classifier__n_estimators': [50, 100, 200],
    'classifier__max_depth': [None, 5, 10],
    'classifier__min_samples_split': [2, 5]}
grid_search = GridSearchCV(full_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
gs_preds = best_model.predict(X_test)
gs_probs = best_model.predict_proba(X_test)[:, 1]

results['Adv_Pipeline+GridSearch'] = {
    'Accuracy': accuracy_score(y_test, gs_preds), 'Precision': precision_score(y_test, gs_preds),
    'Recall': recall_score(y_test, gs_preds), 'F1-score': f1_score(y_test, gs_preds), 'ROC-AUC': roc_auc_score(y_test, gs_probs)}

# AutoML 비교 실험 (Gradient Boosting 대조군 자동 모델링 구현)
automl_pipeline = Pipeline(steps=[                    # 5. 모델 학습 및 평가(2) Gradient Boosting Classifier
    ('preprocessor', preprocessor),
    ('selector', SelectKBest(score_func=f_classif, k=7)),
    ('classifier', GradientBoostingClassifier(random_state=42))])
automl_pipeline.fit(X_train, y_train)
am_preds = automl_pipeline.predict(X_test)
am_probs = automl_pipeline.predict_proba(X_test)[:, 1]

results['AutoML_Sim(GradientBoost)'] = {
    'Accuracy': accuracy_score(y_test, am_preds), 'Precision': precision_score(y_test, am_preds),
    'Recall': recall_score(y_test, am_preds), 'F1-score': f1_score(y_test, am_preds), 'ROC-AUC': roc_auc_score(y_test, am_probs)}

# Feature Importance 시각화 고도화
ohe_cols = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols).tolist()
final_feature_names = np.array(num_cols + ohe_cols)
selector_mask = best_model.named_steps['selector'].get_support()
selected_features = final_feature_names[selector_mask]
importances = best_model.named_steps['classifier'].feature_importances_
fi_df = pd.DataFrame({'Feature': selected_features, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")
barplot = sns.barplot(x='Importance', y='Feature', data=fi_df, palette='viridis', hue='Feature', legend=False)
for p in barplot.patches:
    width = p.get_width()
    plt.text(width + 0.005, p.get_y() + p.get_height()/2 + 0.1, f'{width:.4f}', ha="left", va="center", fontsize=10, fontweight='bold')
plt.title('Highly Advanced Feature Importance (Best Model)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Selected Features', fontsize=12)
plt.tight_layout()
plt.show()

# SHAP 기반 설명 가능성 분석 (XAI)
X_train_transformed = best_model.named_steps['preprocessor'].transform(X_train)
X_train_selected = best_model.named_steps['selector'].transform(X_train_transformed)
X_test_transformed = best_model.named_steps['preprocessor'].transform(X_test)
X_test_selected = best_model.named_steps['selector'].transform(X_test_transformed)

explainer = shap.TreeExplainer(best_model.named_steps['classifier'])
shap_values = explainer.shap_values(X_test_selected)

plt.figure(figsize=(10, 6))
plt.title('SHAP Summary Plot for Explainable AI (XAI)', fontsize=14, fontweight='bold', pad=20)
shap.summary_plot(shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values, 
                  X_test_selected, feature_names=selected_features, show=False)
plt.tight_layout()
plt.show()
# 최종 실험 및 고도화 파이프라인 성능 전체 비교 출력
print(" [실험 파이프라인 최종 성능 비교표] ")
df_results = pd.DataFrame(results).T
print(df_results.round(4))
