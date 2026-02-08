import matplotlib.pyplot as plt
import networkx as nx


def draw_cfa_model_clean(structure, variable_labels, title, filename):
    """
    Малює діаграму CFA без Graphviz, використовуючи NetworkX.
    Автоматично розміщує Фактори зліва, а Змінні справа.
    """
    G = nx.DiGraph()

    # 1. Додаємо вузли та зв'язки
    factors = list(structure.keys())
    all_vars = []

    for factor, variables in structure.items():
        G.add_node(factor, type='latent')
        for var in variables:
            G.add_node(var, type='observed')
            G.add_edge(factor, var)
            all_vars.append(var)

    # 2. Визначаємо координати (Manual Layout for SEM style)
    pos = {}

    # Розміщуємо фактори зліва (x=0), рівномірно по вертикалі
    y_gap_factors = 1.0 / (len(factors) + 1)
    for i, factor in enumerate(factors):
        pos[factor] = (0, 1 - (i + 1) * y_gap_factors)

    # Розміщуємо змінні справа (x=1), згруповано навпроти своїх факторів
    # Але щоб було красиво, розмістимо їх рівномірно по всій висоті
    y_gap_vars = 1.0 / (len(all_vars) + 1)
    current_var_idx = 0

    # Щоб зберегти порядок груп, проходимось знову по структурі
    for factor in factors:
        vars_in_factor = structure[factor]
        for var in vars_in_factor:
            pos[var] = (1, 1 - (current_var_idx + 1) * y_gap_vars)
            current_var_idx += 1

    # 3. Налаштування малювання
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # Малюємо Латентні фактори (Еліпси/Круги)
    nx.draw_networkx_nodes(G, pos, nodelist=factors, node_color='#E6F3FF',
                           node_shape='o', node_size=6000, edgecolors='black', linewidths=1.5)

    # Малюємо Спостережувані змінні (Квадрати)
    # NetworkX 's' = square (квадрат)
    nx.draw_networkx_nodes(G, pos, nodelist=all_vars, node_color='white',
                           node_shape='s', node_size=5000, edgecolors='black', linewidths=1.0)

    # Малюємо стрілки
    nx.draw_networkx_edges(G, pos, edge_color='black', arrows=True, arrowstyle='->', arrowsize=20)

    # 4. ФОРМУВАННЯ ПІДПИСІВ (Це відповідь на ваше питання про дизайн)
    labels = {}
    for node in G.nodes():
        if node in factors:
            # Для факторів просто назва
            labels[node] = node.replace('_', '\n')
        else:
            # ДЛЯ ЗМІННИХ: Код + Опис
            # Використовуємо форматування рядків для переносу
            code = node
            desc = variable_labels.get(code, "")
            # Жирний шрифт не підтримується стандартним text(), але ми можемо зіграти розміром
            # Тут ми просто формуємо текст, а стиль задамо нижче
            labels[node] = f"{code}\n{desc}"

    # Малюємо текст
    # font_size керує загальним розміром. Для різного стилю треба складніший підхід,
    # але для дисертації достатньо чіткого тексту.
    nx.draw_networkx_labels(G, pos, labels, font_size=9, font_family='sans-serif')

    plt.title(title, fontsize=14, pad=20)
    plt.axis('off')  # Прибрати осі

    # Розширюємо межі, щоб текст не обрізався
    plt.margins(0.2)
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=300, bbox_inches='tight')
    plt.show()


# --- ДАНІ (ПРИКЛАД) ---

# 1. Словник описів (Ваше "золоте" рішення для читача)
# Короткі, влучні назви до 2-3 слів
var_desc = {
    # Participation
    'E025': 'Signing Petition',
    'E026': 'Joining Boycotts',
    'E027': 'Attending Demos',
    # Trust / Connectedness
    'E069_11': 'Trust: Parliament',
    'E069_12': 'Trust: Civil Service',
    'E069_17': 'Trust: Courts',
    # Bridging
    'G007_18': 'Trust: Neighborhood',
    'G007_35': 'Trust: Other Religion',
    # Civic
    'F118': 'Justify: Tax Cheat',
    'F119': 'Justify: Bribery',
    # Original Bertelsmann examples (для тесту)
    'SOC_1': 'Social interactions',
    'SOC_2': 'Helping others'
}

# 2. Структура Вашої Моделі (Refined)
refined_model = {
    'Participation': ['E025', 'E026', 'E027'],
    'Connectedness': ['E069_11', 'E069_12', 'E069_17'],
    'Bridging': ['G007_18', 'G007_35'],
    'Civic_Norms': ['F118', 'F119']
}

# 3. Структура Оригінальної Моделі (Bertelsmann - приклад)
original_model = {
    'Social_Relations': ['G007_18', 'G007_35'],
    'Political_Activ': ['E025', 'E026'],
    'Rule_of_Law': ['E069_11', 'F118']
}

# ЗАПУСК
# Малюємо Вашу модель
draw_cfa_model_clean(refined_model, var_desc,
                     "Рис. 2.4. Удосконалена модель (Refined)", "Refined_Model_Clean")

# Малюємо Оригінальну модель
draw_cfa_model_clean(original_model, var_desc,
                     "Рис. 2.3. Оригінальна модель (Bertelsmann)", "Original_Model_Clean")