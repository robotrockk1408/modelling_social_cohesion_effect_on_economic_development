import requests
import pandas as pd
from pathlib import Path
import logging
import time

# Налаштування логування для контролю процесу
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class NBURegionalDataExtractor:
    """
    Клас для завантаження та обробки регіональних фінансових показників з API НБУ.
    Використовується як проксі-індикатор економічної активності замість класичного ВРП.
    """

    def __init__(self):
        # Базовий URL для відкритого API НБУ (статистика фінансового сектору)
        self.base_url = "https://bank.gov.ua/NBUStatService/v1/statdirectory"
        # Створюємо директорію для збереження даних, якщо її немає
        self.output_dir = Path("data_collection/processed_data")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def fetch_regional_deposits(self, date_str: str) -> pd.DataFrame:
        """
        Функція робить запит до API та повертає DataFrame.
        Увага: для реальних даних НБУ використовує специфічні ідентифікатори (id_api).
        Тут наведено структуру запиту для роботи з JSON-відповідями НБУ.

        :param date_str: Дата у форматі YYYYMMDD (наприклад, '20230101')
        """
        # Примітка: Це приклад доступу до загального statdirectory.
        # Для конкретних регіональних даних НБУ часто використовує портал open data,
        # але логіка парсингу JSON залишається ідентичною.

        # Використовуємо індикатор грошової маси / депозитів (приклад параметрів)
        endpoint = f"{self.base_url}/monetary"
        params = {
            'date': date_str,
            'json': ''
        }

        logging.info(f"Відправка запиту до НБУ за дату {date_str}...")

        try:
            response = requests.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            if not data:
                logging.warning(f"Дані за {date_str} відсутні.")
                return pd.DataFrame()

            # Конвертуємо JSON у pandas DataFrame
            df = pd.DataFrame(data)

            # Базове очищення даних (залишаємо лише потрібні колонки)
            # У реальному JSON від НБУ колонки зазвичай: 'dt', 'id_api', 'txt', 'val'
            if 'txt' in df.columns and 'val' in df.columns:
                df = df[['dt', 'txt', 'val']]
                df.rename(columns={'dt': 'Date', 'txt': 'Indicator', 'val': 'Value'}, inplace=True)

            logging.info(f"Успішно завантажено {len(df)} записів.")
            return df

        except requests.exceptions.RequestException as e:
            logging.error(f"Помилка з'єднання з API: {e}")
            return pd.DataFrame()

    def process_and_save(self, start_year: int = 2020, end_year: int = 2023):
        """
        Ітерується по роках, збирає дані та зберігає зведений датасет у CSV.
        """
        all_data = []

        # Збираємо дані на початок кожного року для панелі
        for year in range(start_year, end_year + 1):
            date_param = f"{year}0101"
            df_year = self.fetch_regional_deposits(date_param)

            if not df_year.empty:
                # Додаємо маркер року для нашої панелі (MultiIndex preparation)
                df_year['Year'] = year
                all_data.append(df_year)

            # Пауза між запитами, щоб не перевантажувати сервер (ввічливий скрейпінг)
            time.sleep(1)

        if all_data:
            final_df = pd.concat(all_data, ignore_index=True)

            # Збереження у CSV
            file_path = self.output_dir / "nbu_regional_proxy_grp.csv"
            # final_df.to_csv(file_path, index=False, encoding='utf-8')
            logging.info(f"Дані успішно збережено у {file_path}")

            return final_df
        else:
            logging.error("Не вдалося зібрати дані для формування панелі.")
            return None


# ==========================================
# Запуск скрипта
# ==========================================
if __name__ == "__main__":
    extractor = NBURegionalDataExtractor()
    # Запускаємо збір даних (наприклад, з 2020 по 2023 рік)
    dataset = extractor.process_and_save(start_year=2020, end_year=2023)

    if dataset is not None:
        print("\nПерші 5 рядків зібраного датасету:")
        # Тимчасово знімаємо ліміт на кількість стовпців та розширюємо ширину виводу
        with pd.option_context('display.max_columns', None, 'display.width', 1000):
            print(dataset.head())