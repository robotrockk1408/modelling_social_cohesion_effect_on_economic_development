# import os
#
# # --- КОНФІГУРАЦІЯ ---
# FILE_PATH = r'D:\SC_GRP\git_clone\data\raw\UO.xml'
# OUTPUT_FILE = "data/analysis/uo_structure_sample.txt"
# BYTES_TO_READ = 3000  # Читаємо перші 3 КБ, цього вистачить, щоб побачити теги
#
#
# def peek_xml_structure():
#     print(f"Читаю початок файлу: {FILE_PATH} ...")
#
#     if not os.path.exists(FILE_PATH):
#         print(f"Помилка: Файл не знайдено за шляхом: {FILE_PATH}")
#         return
#
#     # Спробуємо спочатку UTF-8, якщо не вийде - Windows-1251 (стандарт для укр. реєстрів)
#     encodings_to_try = ['utf-8', 'windows-1251']
#
#     content = ""
#     success_encoding = ""
#
#     for enc in encodings_to_try:
#         try:
#             with open(FILE_PATH, 'r', encoding=enc) as f:
#                 content = f.read(BYTES_TO_READ)
#                 success_encoding = enc
#                 break
#         except UnicodeDecodeError:
#             continue
#
#     if not content:
#         print("Не вдалося прочитати файл жодним із стандартних кодувань.")
#         return
#
#     print(f"\n--- УСПІШНО ПРОЧИТАНО (Кодування: {success_encoding}) ---")
#     print("Ось структура твого XML (перші символи):\n")
#     print("-" * 50)
#     print(content)
#     print("-" * 50)
#
#     # Зберігаємо у файл для зручного перегляду
#     with open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
#         f_out.write(f"\n")
#         f_out.write(content)
#
#     print(f"\nЗразок збережено у файл: {OUTPUT_FILE}")
#     print("Відкрий цей файл і подивись назви тегів.")
#
#
# if __name__ == "__main__":
#     peek_xml_structure()

import xml.etree.ElementTree as ET

FILE_PATH = r"D:\SC_GRP\git_clone\data\raw\UO.xml"  # Перевір шлях


def inspect_full_record():
    print("Шукаю приклад ГО для повного аналізу...")

    context = ET.iterparse(FILE_PATH, events=("end",))
    context = iter(context)

    for event, elem in context:
        if elem.tag == 'SUBJECT':
            # Перевіряємо, чи це ГО
            opf_node = elem.find('OPF')
            if opf_node is not None and opf_node.text and 'ГРОМАДСЬКА ОРГАНІЗАЦІЯ' in opf_node.text.upper():
                # Як тільки знайшли першу ГО - виводимо ВЕСЬ її вміст як текст
                print("\n" + "=" * 50)
                print("ЗНАЙДЕНО ЗАПИС! Ось як він виглядає повністю:")
                print("=" * 50 + "\n")

                # Магія: конвертуємо об'єкт XML назад у рядок тексту
                raw_xml = ET.tostring(elem, encoding='unicode')
                print(raw_xml)

                print("\n" + "=" * 50)
                print("Скопіюй цей вивід у чат!")
                return  # Зупиняємо скрипт після першого ж успіху

            elem.clear()


if __name__ == "__main__":
    inspect_full_record()