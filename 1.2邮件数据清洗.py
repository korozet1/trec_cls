import pandas as pd
import os
import re   # 正则化  邮箱地址   手机号  名字
import zhconv  # 繁简体转换
import jieba
import jieba.posseg as psg
from tqdm import tqdm   # 进度条


# 将当前目录设置为工作目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 结巴不输出日志
jieba.setLogLevel(jieba.logging.INFO)


def clean_data(email):

    # 1. 去除非中文字符
    email = re.sub(r'[^\u4e00-\u9fa5]', '', email)
    # 2. 繁体转简体
    email = zhconv.convert(email,'zh-cn')
    # 3. 邮件词性筛选
    email_pos = psg.cut(email)    #  单词 词性
    # 名词，人名，地名，机构团体名，动词，形容词
    allow_pos = ['n', 'nr', 'ns', 'nt', 'v', 'a']
    email = []
    for item in email_pos:
        word = item.word
        pos = item.flag
        #  单词 词性
        if pos in allow_pos:
            email.append(word)

    # 4. 转换成 str 类型
    # email = ' '.join(email)
    email = str(email)


    return email


def clean_email_data():

    # 获取数据
    train_data = pd.read_csv('./data/01-原始邮件数据-训练集.csv')

    emails, labels = [], []
    progress = tqdm(range(len(train_data)), desc='清洗进度')
    for email, label in zip(train_data['emails'], train_data['labels']):
        # 清洗语料
        email = clean_data(email)
        # 长度为0的数据剔除
        if not email or str(email) == '[]' or str(email).strip() == '':
            progress.update()  # 即使跳过，也要更新进度条，否则最后进度条跑不满
            continue
        # 缓存清洗结果
        labels.append(label)
        emails.append(email)

        # 更新进度
        progress.update()

    # 存储到 csv 文件中
    train_data = pd.DataFrame()
    train_data['emails'] = emails
    train_data['labels'] = labels
    train_data.to_csv('data/02-清洗后的数据-训练集.csv')


if __name__ == '__main__':
    clean_email_data()