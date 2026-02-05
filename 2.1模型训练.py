# 1.导入依赖包及其他设置
# 1.1 导入依赖包
import os
import jieba
from sklearn.naive_bayes import MultinomialNB
import pickle
import joblib


# 1.1 将当前目录设置为工作目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1.2 结巴不输出日志
jieba.setLogLevel(jieba.logging.INFO)


if __name__ == '__main__':
    print('>>> 模型训练中......')
    # 1.加载训练数据
    train_data = pickle.load(open('data/03-模型训练数据.pkl', 'rb'))
    # 2.初始化模型
    model = MultinomialNB()
    model.fit(train_data['emails'], train_data['labels'])
    # 3.模型存储
    joblib.dump(model, 'data/04-邮件分类模型.pkl')