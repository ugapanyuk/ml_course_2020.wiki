# Рубежный контроль №2

#### Необходимо подготовить отчет по рубежному контролю и разместить его в Вашем репозитории. Вы можете использовать титульный лист, или в начале ноутбука в текстовой ячейке указать Ваши Ф.И.О. и группу.

## Тема: Методы построения моделей машинного обучения.

В рамках рубежного контроля Вы можете решить на выбор или 1) задачу классификации текста или 2) задачу классификации/регрессии/кластеризации данных (по вариантам).

Студентам групп ИУ5И-21М, ИУ5И-22М рекомендуется решить задачу 1) на основе датасета для Вашего языка.

## Задача 1. Классификация текстов на основе методов наивного Байеса.

Данный вариант выполняется на основе материалов лекции [часть 1](https://nbviewer.jupyter.org/github/ugapanyuk/ml_course_2020/blob/master/common/notebooks/text/text.ipynb) и [часть 2.](https://nbviewer.jupyter.org/github/ugapanyuk/ml_course_2020/blob/master/common/notebooks/nb/nb.ipynb)

Необходимо решить задачу классификации текстов на основе любого выбранного Вами датасета (кроме примера, который рассматривался в лекции). Классификация может быть бинарной или многоклассовой. Целевой признак из выбранного Вами датасета может иметь любой физический смысл, примером является задача анализа тональности текста. 

Необходимо сформировать признаки на основе CountVectorizer или TfidfVectorizer.

В качестве классификаторов необходимо использовать два классификатора, не относящихся к наивным Байесовским методам (например, LogisticRegression, LinearSVC), а также Multinomial Naive Bayes (MNB), Complement Naive Bayes (CNB), Bernoulli Naive Bayes.

Для каждого метода необходимо оценить качество классификации с помощью хотя бы двух метрик качества классификации (например, Accuracy, ROC-AUC).

Сделате выводы о том, какой классификатор осуществляет более качественную классификацию на Вашем наборе данных.

## Задача 2. Выполнение классификации/регрессии/кластеризации данных (по вариантам).

Номер приведенного ниже набора данных соответствует номеру Вашего варианта (номер в списке группы).

Для студентов групп ИУ5И-21М, ИУ5И-22М (если они решают задачу 2 вместо задачи 1) номер варианта = 15 + номер в списке группы. 

### Вариант №1 (для группы ИУ5-21М). 

Для заданного набора данных постройте модели классификации или регрессии (в зависимости от конкретной задачи, рассматриваемой в наборе данных). Для построения модели используйте методы ближайших соседей, машины опорных векторов и деревьев решений. Оцените качество модели на основе подходящих метрик качества (не менее трех метрик). Какие метрики качества Вы использовали и почему? Какие выводы Вы можете сделать о качестве построенных моделей?

### Вариант №2 (для группы ИУ5-22М). 

Для заданного набора данных постройте модели классификации или регрессии (в зависимости от конкретной задачи, рассматриваемой в наборе данных). Для построения модели используйте ансамблевые модели: случайный лес и градиентный бустинг. Оцените качество модели на основе подходящих метрик качества (не менее трех метрик). Какие метрики качества Вы использовали и почему? Какие выводы Вы можете сделать о качестве построенных моделей?

### Вариант №3 (для группы ИУ5-23М).  

Для заданного набора данных решите задачу кластеризации с использованием методов 1) K-Means, 2) DBSCAN и 3) Birch. Оцените качество модели на основе подходящих метрик качества (не менее двух метрик, если это возможно). Какие метрики качества Вы использовали и почему? Какие выводы Вы можете сделать о качестве построенных моделей?

### Вариант №4 (для группы ИУ5-24М).  

Для заданного набора данных решите задачу кластеризации с использованием методов 1) MeanShift, 2) спектральной и 3)  иерархической кластеризации. Оцените качество модели на основе подходящих метрик качества (не менее двух метрик, если это возможно). Какие метрики качества Вы использовали и почему? Какие выводы Вы можете сделать о качестве построенных моделей?

### Наборы данных (для классификации/регрессии/кластеризации)

При решении задач можно выбирать любое подмножество признаков из приведенного датасета. 
При решении задачи кластеризации целевой признак может быть проигнорирован или может быть использован в качестве одного из признаков кластеризации.

1. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_boston.html#sklearn.datasets.load_boston
1. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html#sklearn.datasets.load_iris
1. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html#sklearn.datasets.load_wine
1. https://www.kaggle.com/carlolepelaars/toy-dataset
1. https://www.kaggle.com/ronitf/heart-disease-uci
1. https://www.kaggle.com/mohansacharya/graduate-admissions (файл Admission_Predict.csv)
1. https://www.kaggle.com/mohansacharya/graduate-admissions (файл Admission_Predict_Ver1.1.csv)
1. https://www.kaggle.com/lava18/google-play-store-apps
1. https://www.kaggle.com/rubenssjr/brasilian-houses-to-rent
1. https://www.kaggle.com/jessemostipak/hotel-booking-demand
1. https://www.kaggle.com/karangadiya/fifa19
1. https://www.kaggle.com/fivethirtyeight/fivethirtyeight-comic-characters-dataset (файл dc-wikia-data.csv)
1. https://www.kaggle.com/fivethirtyeight/fivethirtyeight-comic-characters-dataset (файл marvel-wikia-data.csv)
1. https://www.kaggle.com/noriuk/us-education-datasets-unification-project (файл states_all.csv)
1. https://www.kaggle.com/noriuk/us-education-datasets-unification-project (файл states_all_extended.csv)
1. https://www.kaggle.com/san-francisco/sf-restaurant-scores-lives-standard
1. https://www.kaggle.com/mathan/fifa-2018-match-statistics
1. https://www.kaggle.com/rhuebner/human-resources-data-set
1. https://www.kaggle.com/arindam235/startup-investments-crunchbase
1. https://www.kaggle.com/fmejia21/trump-impeachment-polls