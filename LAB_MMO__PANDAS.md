# Лабораторная работа 
## Изучение библиотек обработки данных.

**Цель лабораторной работы:** изучение библиотек обработки данных Pandas и PandaSQL.

### Требования к отчету:
Отчет по лабораторной работе должен содержать:
1. титульный лист;
1. описание задания;
1. текст программы;
1. экранные формы с примерами выполнения программы.

### Задание:

#### Часть 1.
Выполните первое демонстрационное задание "demo assignment" под названием "Exploratory data analysis with Pandas" со страницы курса https://mlcourse.ai/assignments

Условие задания - https://nbviewer.jupyter.org/github/Yorko/mlcourse_open/blob/master/jupyter_english/assignments_demo/assignment01_pandas_uci_adult.ipynb?flush_cache=true 

Официальный датасет находится здесь, но данные и заголовки хранятся отдельно, что неудобно для анализа - https://archive.ics.uci.edu/ml/datasets/Adult 

Поэтому готовый набор данных для лабораторной работы удобнее скачать здесь - https://raw.githubusercontent.com/Yorko/mlcourse.ai/master/data/adult.data.csv (удобнее всего нажать на данной ссылке правую кнопку мыши и выбрать в контекстном меню пункт "сохранить ссылку", будет предложено сохранить файл в формате CSV)

Пример решения задания - https://www.kaggle.com/kashnitsky/a1-demo-pandas-and-uci-adult-dataset-solution 

#### Часть 2.
Выполните следующие запросы с использованием двух различных библиотек - [Pandas](https://pandas.pydata.org) и [PandaSQL](https://github.com/yhat/pandasql): 
- один произвольный запрос на соединение двух наборов данных 
- один произвольный запрос на группировку набора данных с использованием функций агрегирования

Сравните время выполнения каждого запроса в Pandas и PandaSQL.

В качестве примеров можно использовать следующие статьи:
- https://www.shanelynn.ie/summarising-aggregation-and-grouping-data-in-python-pandas/ 
- https://www.shanelynn.ie/merge-join-dataframes-python-pandas-index-1/ (в разделе "Example data" данной статьи содержится рекомендуемый набор данных для проведения экспериментов).

Пример сравнения Pandas и PandaSQL - https://github.com/miptgirl/udacity_engagement_analysis/blob/master/pandasql_example.ipynb

Набор упражнений по Pandas с решениями - https://github.com/guipsamora/pandas_exercises