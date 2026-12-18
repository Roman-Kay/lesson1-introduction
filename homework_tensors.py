import torch


def matrix_operations(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Вернуть A.T, A @ B, A * B.T и сумму A для матриц обратных форм."""
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.T.shape:
        raise ValueError("Ожидаются матрицы форм (m, n) и (n, m).")
    if a.dtype != b.dtype or a.device != b.device:
        raise ValueError("Тип данных и устройство матриц должны совпадать.")
    if a.dtype not in (torch.float32, torch.float64):
        raise TypeError("Для этого примера используйте float32 или float64.")

    return a.T, a @ b, a * b.T, a.sum()


def main() -> None:
    """Выполнить задания 1.1–1.4 и проверить формы и значения."""
    print("1.1. Создание тензоров")
    generator = torch.Generator().manual_seed(42)
    random_values = torch.rand(3, 4, generator=generator)
    zeros = torch.zeros(2, 3, 4)
    ones = torch.ones(5, 5)
    grid = torch.arange(16).reshape(4, 4)
    for name, tensor in (
        ("Случайные числа", random_values),
        ("Нули", zeros),
        ("Единицы", ones),
        ("Числа от 0 до 15", grid),
    ):
        print(f"{name}, форма {tuple(tensor.shape)}\n{tensor}")
    assert random_values.shape == (3, 4) and ((random_values >= 0) & (random_values < 1)).all()
    assert zeros.shape == (2, 3, 4) and (zeros == 0).all()
    assert ones.shape == (5, 5) and (ones == 1).all()
    torch.testing.assert_close(grid.flatten(), torch.arange(16))

    print("\n1.2. Операции с матрицами")
    a = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    b = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)
    transposed, product, elementwise, total = matrix_operations(a, b)
    for name, tensor in (
        ("A", a),
        ("B", b),
        ("A.T", transposed),
        ("A @ B", product),
        ("A * B.T", elementwise),
        ("Сумма A", total),
    ):
        print(f"{name}, форма {tuple(tensor.shape)}\n{tensor}")
    torch.testing.assert_close(transposed[0], torch.tensor([1.0, 5.0, 9.0]))
    torch.testing.assert_close(product, torch.tensor([
        [70.0, 80.0, 90.0],
        [158.0, 184.0, 210.0],
        [246.0, 288.0, 330.0],
    ]))
    torch.testing.assert_close(elementwise[0], torch.tensor([1.0, 8.0, 21.0, 40.0]))
    torch.testing.assert_close(total, torch.tensor(78.0))

    print("\n1.3. Индексация и срезы")
    # Оси куба: слой, строка и столбец. Строку и столбец берём из каждого слоя.
    cube = torch.arange(125).reshape(5, 5, 5)
    first_row = cube[:, 0, :]
    last_column = cube[:, :, -1]
    central_square = cube[2, 1:3, 1:3]
    even_indices = cube[::2, ::2, ::2]
    for name, tensor in (
        ("Первая строка каждого слоя", first_row),
        ("Последний столбец каждого слоя", last_column),
        ("Квадрат 2×2 в среднем слое", central_square),
        ("Индексы 0, 2, 4 по каждой оси", even_indices),
    ):
        print(f"{name}, форма {tuple(tensor.shape)}\n{tensor}")
    assert first_row.shape == last_column.shape == (5, 5)
    torch.testing.assert_close(central_square, torch.tensor([[56, 57], [61, 62]]))
    assert even_indices.shape == (3, 3, 3) and even_indices[-1, -1, -1].item() == 124

    print("\n1.4. Изменение формы")
    values = torch.arange(24)
    for shape in ((2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)):
        reshaped = values.reshape(shape)
        print(f"Форма {tuple(reshaped.shape)}\n{reshaped}")
        assert reshaped.shape == shape
        torch.testing.assert_close(reshaped.flatten(), values)


if __name__ == "__main__":
    main()
