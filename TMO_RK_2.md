# Рубежный контроль №2

#### Необходимо подготовить отчет по рубежному контролю и разместить его в Вашем репозитории. Вы можете использовать титульный лист, или в начале ноутбука в текстовой ячейке указать Ваши Ф.И.О. и группу.

## Тема: Технологии использования и оценки моделей машинного обучения.

В рамках рубежного контроля Вы можете решить на выбор или 1) задачу классификации текста или 2) задачу кластеризации данных (по вариантам).

## Задача 1. Классификация текстов на основе методов наивного Байеса.

Данный вариант выполняется на основе материалов лекции [часть 1](https://nbviewer.jupyter.org/github/ugapanyuk/ml_course_2020/blob/master/common/notebooks/text/text.ipynb) и [часть 2.](https://nbviewer.jupyter.org/github/ugapanyuk/ml_course_2020/blob/master/common/notebooks/nb/nb.ipynb)

Необходимо решить задачу классификации текстов на основе любого выбранного Вами датасета (кроме примера, который рассматривался в лекции). Классификация может быть бинарной или многоклассовой. Целевой признак из выбранного Вами датасета может иметь любой физический смысл, примером является задача анализа тональности текста. 

Необходимо сформировать признаки на основе CountVectorizer или TfidfVectorizer.

В качестве классификаторов необходимо использовать два классификатора, не относящихся к наивным Байесовским методам (например, LogisticRegression, LinearSVC), а также Multinomial Naive Bayes (MNB), Complement Naive Bayes (CNB), Bernoulli Naive Bayes.

Для каждого метода необходимо оценить качество классификации с помощью хотя бы одной метрики качества классификации (например, Accuracy).

Сделате выводы о том, какой классификатор осуществляет более качественную классификацию на Вашем наборе данных.

## Задача 2. Кластеризация данных (по вариантам).

Номер приведенного ниже набора данных соответствует номеру Вашего варианта (номер в списке группы). Для студентов группы ИУ5Ц-81Б номер варианта = 25 + номер в списке группы. 

Кластеризуйте данные с помощью двух алгоритмов кластеризации (варианты по группам приведены в таблице).

| Группа | Алгоритм №1 | Алгоритм №2 |
| --- | --- | --- |
| ИУ5-61Б, ИУ5Ц-81Б | K-Means | DBSCAN |
| ИУ5-62Б | MeanShift | иерархическая кластеризация |
| ИУ5-63Б | K-Means (k-means++) | Birch |
| ИУ5-64Б | K-Means (Mini Batch K-Means) | спектральная кластеризация |
| РТ5-61Б | MeanShift | DBSCAN |

Сравните качество кластеризации с помощью следующих метрик качества кластеризации (если это возможно для Вашего набора данных):
1) Adjusted Rand index
2) Adjusted Mutual Information
3) Homogeneity, completeness, V-measure
4) Коэффициент силуэта

Сделате выводы о том, какой алгоритм осуществляет более качественную кластеризацию на Вашем наборе данных.

### Наборы данных (для кластеризации)

Можно выбирать любое подмножество признаков из приведенного датасета.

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
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2000 точек. Форма кластеров - 'circles'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2000 точек. Форма кластеров - 'moons'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2000 точек. Форма кластеров - 'blobs'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2000 точек. Форма кластеров - 'aniso'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2000 точек. Форма кластеров - 'varied'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2500 точек. Форма кластеров - 'circles'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2500 точек. Форма кластеров - 'moons'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2500 точек. Форма кластеров - 'blobs'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2500 точек. Форма кластеров - 'aniso'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 2500 точек. Форма кластеров - 'varied'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 3000 точек. Форма кластеров - 'circles'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 3000 точек. Форма кластеров - 'moons'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 3000 точек. Форма кластеров - 'blobs'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 3000 точек. Форма кластеров - 'aniso'.
1. Генерация набора данных с использованием функции datasets.make_blobs библиотеки scikit-learn на 3000 точек. Форма кластеров - 'varied'.