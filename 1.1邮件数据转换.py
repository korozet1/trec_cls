import pandas as pd
import os
import codecs
import re
import jieba
import jieba.posseg as psg
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
import pickle
import time
from tqdm import tqdm

# 将当前目录设置为工作目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 结巴不输出日志
jieba.setLogLevel(jieba.logging.INFO)


def load_email_data():
    # 读取邮件目录
    filenames, labels = [], []
    with open('trec06c/full/index') as file:
        for line in file:
            # print(f'单行数据：{line}')
            label, path = line.strip().split()  # path 邮件标签  ../data/001/002
            labels.append(label)
            filenames.append(path)  # filenames 邮件标签  ../data/001/002

    # 读取邮件内容
    os.chdir('trec06c/data')
    contents = []
    for filename in filenames:
        with open(filename, encoding='gbk', errors='ignore') as file:
            # print(f'文件名：{filename}')
            content = file.read()
            contents.append(content)  # contents 邮件内容
            # print(f'文件内容：{content}')

    # 数据集分割
    x_train, x_test, y_train, y_test = train_test_split(contents,labels,
                                                        test_size=0.2,
                                                        stratify=labels)

    # 存储到 csv 文件中
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    train_data = pd.DataFrame()
    train_data['emails'] = x_train
    train_data['labels'] = y_train
    train_data.to_csv('./data/01-原始邮件数据-训练集.csv')

    test_data = pd.DataFrame()
    test_data['emails'] = x_test
    test_data['labels'] = y_test
    test_data.to_csv('./data/01-原始邮件数据-测试集.csv')


if __name__ == '__main__':
    load_email_data()
