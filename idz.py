# -*- coding: utf-8 -*-
"""
IDZ Functional Programming Solution
"""

from dataclasses import dataclass
from typing import Iterator, Iterable, Tuple, Dict, List, Optional
from itertools import islice
import numpy as np
import pandas as pd
import yfinance as yf

# ==========================================
# Частина 1. Доменні типи (Immutable Data Structures)
# ==========================================

@dataclass(frozen=True)
class PricePoint:
    """
    Точка цінового ряду: тикер, дата, ціна закриття.
    Незмінна структура (frozen=True).
    """
    asset: str          # Назва активу ('IBM', 'S&P500'...)
    date: pd.Timestamp  # Дата
    close: float        # Ціна закриття

@dataclass(frozen=True)
class ReturnPoint:
    """
    Точка ряду лог-прибутків.
    """
    asset: str
    date: pd.Timestamp
    log_return: float

# ==========================================
# Частина 2. Чисті функції обробки даних (DataFrame)
# ==========================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Чиста функція очищення даних від пропущених значень.
    Створює копію і повертає новий DataFrame без NA.
    """
    return df.dropna().copy()

def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Чиста функція MinMax нормалізації (0..1).
    Формула: (X - X_min) / (X_max - X_min)
    """
    df_clean = df.copy() # Уникаємо side effects
    
    # Використовуємо apply для функціонального стилю по кожному стовпцю
    def minmax_scale(series: pd.Series) -> pd.Series:
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return series.apply(lambda x: 0.0) # Якщо всі значення однакові
        return (series - min_val) / (max_val - min_val)

    return df_clean.apply(minmax_scale)

def describe_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Чиста функція, яка повертає таблицю з описовою статистикою.
    Транспонує результат для зручності читання.
    """
    return df.describe().T

# ==========================================
# Частина 3. Підготовка наборів даних для ML
# ==========================================

def create_univariate_dataset(series: np.ndarray, window_size: int, forecast_horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Створює univariate набір для прогнозування (Windowing).
    X: [t, t+1, ..., t+w-1]
    y: [t+w, ..., t+w+h-1]
    """
    # Генератор для створення вікон
    def window_generator():
        end_idx = len(series) - window_size - forecast_horizon + 1
        for i in range(end_idx):
            x_window = series[i : i + window_size]
            y_window = series[i + window_size : i + window_size + forecast_horizon]
            yield x_window, y_window

    # Матеріалізація генератора в масиви numpy
    data = list(window_generator())
    if not data:
        return np.array([]), np.array([])
        
    X, y = zip(*data)
    return np.array(X), np.array(y)

def create_multivariate_dataset(df: pd.DataFrame, target_col: str, window_size: int, forecast_horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Створює multivariate набір для прогнозування.
    X: матриця (window_size x features)
    y: вектор (forecast_horizon) цільової змінної
    """
    values = df.values
    # Знаходимо індекс цільової колонки
    try:
        target_idx = df.columns.get_loc(target_col)
    except KeyError:
        raise ValueError(f"Column {target_col} not found in DataFrame")

    def multivariate_generator():
        end_idx = len(df) - window_size - forecast_horizon + 1
        for i in range(end_idx):
            X_window = values[i : i + window_size]
            y_window = values[i + window_size : i + window_size + forecast_horizon, target_idx]
            yield X_window, y_window

    data = list(multivariate_generator())
    if not data:
        return np.array([]), np.array([])

    X, y = zip(*data)
    return np.array(X), np.array(y)

# ==========================================
# Частина 4. "Лінива" обробка потоків (Generators)
# ==========================================

def iter_market_data(start: str = "2023-01-01", end: str = "2024-01-01") -> Iterator[PricePoint]:
    """
    Генератор, що завантажує дані та видає їх по одній точці (PricePoint).
    Це "Impure" функція (side effect: HTTP запит), але вона ізольована.
    """
    tickers = {
        'IBM': 'IBM',
        'S&P500': '^GSPC',
        'Dow30': '^DJI',
        'Gold': 'GC=F',
        'CrudeOil': 'CL=F'
    }

    print("-> Downloading market data...")
    for name, ticker in tickers.items():
        # yf.download може повертати DataFrame з MultiIndex, якщо кілька тікерів, 
        # або простий, якщо один. Тут завантажуємо по одному.
        raw = yf.download(ticker, start=start, end=end, progress=False)
        
        # Перевірка на порожній результат
        if raw.empty:
            continue
            
        close_series = raw['Close']
        
        # Обробка нюансів yfinance (інколи повертає DataFrame замість Series)
        if isinstance(close_series, pd.DataFrame):
            close_series = close_series.iloc[:, 0]
            
        # Видаляємо NaN та ітеруємось
        for date, price in close_series.dropna().items():
            yield PricePoint(asset=name, date=date, close=float(price))

def iter_log_returns(points: Iterable[PricePoint]) -> Iterator[ReturnPoint]:
    """
    Чиста функція-генератор. Приймає потік цін, повертає потік лог-прибутків.
    Тримає в пам'яті лише останню ціну для кожного активу (Stateful generator).
    """
    last_prices: Dict[str, float] = {}

    for p in points:
        prev_price = last_prices.get(p.asset)
        
        # Якщо є попередня ціна - рахуємо прибуток
        if prev_price is not None:
            # log_return = ln(current / previous)
            log_ret = float(np.log(p.close / prev_price))
            yield ReturnPoint(asset=p.asset, date=p.date, log_return=log_ret)
        
        # Оновлюємо стан (запам'ятовуємо поточну ціну)
        last_prices[p.asset] = p.close

def returns_to_dataframe(returns: Iterable[ReturnPoint]) -> pd.DataFrame:
    """
    Конвертує потік ReturnPoint у DataFrame (Date x Asset).
    """
    records = [
        {"Date": r.date, "Asset": r.asset, "LogReturn": r.log_return}
        for r in returns
    ]
    
    if not records:
        return pd.DataFrame()
        
    df = pd.DataFrame(records)
    # Pivot table: рядки - дати, стовпці - активи
    return df.pivot(index="Date", columns="Asset", values="LogReturn").sort_index()

# ==========================================
# Частина 5. Main (Side Effects & Orchestration)
# ==========================================

def main():
    print("=== PART 1: Pandas Functional Pipeline ===")
    
    # 1. Завантаження (Impure part)
    # Для демонстрації візьмемо короткий період
    try:
        # Для сумісності з попереднім кодом - завантажимо спочатку в DF
        # (Або використаємо returns_to_dataframe з потоку цін, якщо хочемо)
        print("Loading data via generator and converting to DataFrame...")
        price_stream = iter_market_data(start="2023-01-01", end="2023-06-01")
        
        # Тимчасово збережемо ціни в DF для тестування функцій clean/normalize
        records = [{"Date": p.date, "Asset": p.asset, "Close": p.close} for p in price_stream]
        df_raw = pd.DataFrame(records).pivot(index="Date", columns="Asset", values="Close")
        
        print(f"\nRaw DataFrame Shape: {df_raw.shape}")
        
        # 2. Очищення (Pure)
        df_clean = clean_data(df_raw)
        print(f"Cleaned DataFrame Shape: {df_clean.shape}")
        
        # 3. Нормалізація (Pure)
        df_norm = normalize_data(df_clean)
        print("\nNormalized Data (First 3 rows):")
        print(df_norm.head(3))
        
        # 4. Статистика (Pure)
        stats = describe_statistics(df_clean)
        print("\nDescriptive Statistics:")
        print(stats)
        
        # 5. Підготовка датасетів (Pure)
        print("\nCreating Datasets for ML...")
        # Univariate (на прикладі першої колонки 'IBM')
        col_name = df_clean.columns[0]
        series = df_clean[col_name].values
        X_uni, y_uni = create_univariate_dataset(series, window_size=5, forecast_horizon=1)
        print(f"Univariate ({col_name}): X shape={X_uni.shape}, y shape={y_uni.shape}")
        
        # Multivariate
        X_multi, y_multi = create_multivariate_dataset(df_clean, target_col=col_name, window_size=5, forecast_horizon=1)
        print(f"Multivariate (Target={col_name}): X shape={X_multi.shape}, y shape={y_multi.shape}")

    except Exception as e:
        print(f"Error in Part 1: {e}")


    print("\n=== PART 2: Lazy Generator Pipeline (Stream) ===")
    
    # Створюємо новий потік (оскільки попередній генератор вичерпано)
    prices = iter_market_data(start="2023-06-01", end="2023-07-01")
    
    # Перетворюємо на потік прибутків
    log_rets = iter_log_returns(prices)
    
    # "Споживаємо" перші 5 елементів (islice)
    print("\nFirst 5 Log Returns from Stream:")
    first_5 = list(islice(log_rets, 5))
    for r in first_5:
        print(r)
        
    # Решту потоку можна конвертувати в DataFrame
    # (зверніть увагу: перші 5 точок вже "з'їдені", DF буде з решти)
    print("\nConverting remaining stream to DataFrame...")
    df_rest = returns_to_dataframe(log_rets)
    print(df_rest.head())

if __name__ == "__main__":
    main()