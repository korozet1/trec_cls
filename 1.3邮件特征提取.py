import pandas as pd
import os
import codecs
import re
import zhconv
import jieba
import jieba.posseg as psg
from sklearn.feature_extraction.text import CountVectorizer  # 向量计数
from sklearn.model_selection import train_test_split
import pickle
import time
from tqdm import tqdm


# 将当前目录设置为工作目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 结巴不输出日志
jieba.setLogLevel(jieba.logging.INFO)


def extract_email_feature():

    train_data = pd.read_csv('data/02-清洗后的数据-训练集.csv')

    # 提取特征
    transfer = CountVectorizer(max_features=10000)
    emails = transfer.fit_transform(train_data['emails'])  # 特征预处理（归一化、标准化）
    # print('特征数量:', emails.shape)
    # print('特征数量:',emails.toarray().tolist()[0])
    # 将转换后的训练数据存储
    train_data_dict = {}
    train_data_dict['emails'] = emails.toarray().tolist()
    train_data_dict['labels'] = train_data['labels'].tolist()
    pickle.dump(train_data_dict, open('data/03-模型训练数据.pkl', 'wb'), 3)  # wb 写  二进制

    # 将提取到的特征进行存储
    feature_names = transfer.get_feature_names_out()
    # print(
    #     '特征名称:',
    #     feature_names
    # )
    print('特征数量:', len(feature_names))
    pickle.dump(feature_names, open('data/03-模型训练特征.pkl', 'wb'), 3)


if __name__ == '__main__':
    extract_email_feature()