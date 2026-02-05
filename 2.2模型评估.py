import pickle
import pandas as pd
import joblib
import os
import re
import zhconv  # 繁体转简体
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import jieba.posseg as psg

# 将当前目录设置为工作目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# 清理数据
def clean_data(email):
    # 1. 去除非中文字符
    email = re.sub(r'[^\u4e00-\u9fa5]', '', email)
    # 2. 繁体转简体
    email = zhconv.convert(email, 'zh-cn')
    # 3. 邮件词性筛选
    email_pos = psg.cut(email)
    # jieba词性类别定义[名词，人名，地名，机构团体名，动词，形容词]
    allow_pos = ['n', 'nr', 'ns', 'nt', 'v', 'a']
    email = []
    for item in email_pos:
        word = item.word
        pos = item.flag
        if pos in allow_pos:
            email.append(word)

    # 4. 转换成 str 类型
    email = ' '.join(email)

    return email


# 模型评估
def evaluate():
    print('>>> 模型评估中......')
    # 加载数据

    # 特征提取器
    vocab = pickle.load(open('data/03-模型训练特征.pkl', 'rb'))
    print('特征数量:', len(vocab))
    transfer = CountVectorizer(vocabulary=vocab)

    # 加载模型
    model = joblib.load('data/04-邮件分类模型.pkl')
    # 测试集评估
    test_data = pd.read_csv('data/01-原始邮件数据-测试集.csv')
    y_pred = []
    for email in test_data['emails']:
        # 数据清洗
        email = clean_data(email)
        # 特征提取
        email = transfer.transform([email])
        email = email.toarray().tolist()
        # 模型计算
        output = model.predict(email)
        # 存储结果
        y_pred.append(output[0])

    y_true = test_data['labels'].tolist()
    # 样本数量
    samples = len(test_data)
    print('samples:', samples)
    # 准确率
    accuracy = accuracy_score(y_pred,y_true)
    print('accuracy: %.2f' % accuracy)
    # 精度
    precision = precision_score(y_pred, y_true, pos_label='spam')
    print('precision: %.2f' % precision)
    # 召回率
    recall = recall_score(y_pred, y_true, pos_label='spam')
    print('recall: %.2f' % recall)

    # 分类报告
    report = classification_report(y_pred, y_true)
    print(f'分类报告：{report}')

    # 存储评估结果
    eval_result = {
        'sample_num': samples,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'cls_report':report
    }
    pickle.dump(eval_result, open('data/05-模型评估结果.pkl', 'wb'), 3)


if __name__ == '__main__':
    evaluate()
