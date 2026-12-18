import time
from collections.abc import Callable
from statistics import median

import torch


Operation = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
SHAPES = ((64, 1024, 1024), (128, 512, 512), (256, 256, 256))
OPERATIONS: dict[str, Operation] = {
    "Матричное умножение": torch.matmul,
    "Сложение": torch.add,
    "Умножение": torch.mul,
    "Транспонирование": lambda a, b: a.transpose(-2, -1),
    "Сумма": lambda a, b: a.sum(),
}


def measure_ms(
    operation: Operation, a: torch.Tensor, b: torch.Tensor, repeats: int = 3
) -> float:
    """Вернуть медианное время операции в мс после одного прогрева."""
    if repeats < 1:
        raise ValueError("Нужен хотя бы один замер.")
    if a.ndim != 3 or a.shape != b.shape or a.shape[-2] != a.shape[-1] or a.numel() == 0:
        raise ValueError("Ожидаются два непустых пакета квадратных матриц одной формы.")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise TypeError("Для сравнения используйте float32 на обоих устройствах.")
    if a.device != b.device or a.device.type not in ("cpu", "cuda"):
        raise ValueError("Оба тензора должны находиться на одном устройстве CPU или CUDA.")

    operation(a, b)
    samples = []
    if a.is_cuda:
        stream = torch.cuda.current_stream(a.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        # Инициализируем события и дожидаемся прогрева перед первым замером.
        start.record(stream)
        end.record(stream)
        end.synchronize()
        for _ in range(repeats):
            start.record(stream)
            result = operation(a, b)
            end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end))
            del result
    else:
        for _ in range(repeats):
            start_time = time.time()
            result = operation(a, b)
            samples.append((time.time() - start_time) * 1000)
            del result
    return median(samples)


def check_operations(device: torch.device) -> None:
    """Сверить результаты всех пяти операций на маленьких матрицах."""
    a = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], device=device)
    b = torch.tensor([[[2.0, 1.0], [0.0, 3.0]]], device=device)
    expected = (
        [[[2.0, 7.0], [6.0, 15.0]]],
        [[[3.0, 3.0], [3.0, 7.0]]],
        [[[2.0, 2.0], [0.0, 12.0]]],
        [[[1.0, 3.0], [2.0, 4.0]]],
        10.0,
    )
    for operation, values in zip(OPERATIONS.values(), expected):
        torch.testing.assert_close(operation(a, b), torch.tensor(values, device=device))


def main() -> None:
    """Проверить операции и сравнить CPU и CUDA для каждой заданной формы."""
    cuda_available = torch.cuda.is_available()
    cpu = torch.device("cpu")
    check_operations(cpu)
    if cuda_available:
        cuda = torch.device("cuda")
        check_operations(cuda)
    else:
        print("CUDA недоступна. В таблицах будут только замеры CPU.")

    generator = torch.Generator().manual_seed(42)
    for shape in SHAPES:
        a = torch.rand(shape, dtype=torch.float32, generator=generator)
        b = torch.rand(shape, dtype=torch.float32, generator=generator)
        if cuda_available:
            a_cuda, b_cuda = a.to(cuda), b.to(cuda)

        print(f"\nФорма {shape} (пакет, строки, столбцы)")
        print(f"{'Операция':<24} | {'CPU (мс)':>12} | {'CUDA (мс)':>12} | {'Ускорение':>10}")
        speedups = {}
        for name, operation in OPERATIONS.items():
            cpu_ms = measure_ms(operation, a, b)
            cuda_time, speedup = "—", "—"
            if cuda_available:
                cuda_ms = measure_ms(operation, a_cuda, b_cuda)
                cuda_time = f"{cuda_ms:.6f}"
                # Время представления может оказаться ниже разрешения таймера.
                if cpu_ms > 0 and cuda_ms > 0:
                    speedups[name] = cpu_ms / cuda_ms
                    speedup = f"{speedups[name]:.2f}x"
            print(f"{name:<24} | {cpu_ms:12.6f} | {cuda_time:>12} | {speedup:>10}")
        if speedups:
            compute_speedups = {}

            for name, ratio in speedups.items():
                if name != "Транспонирование":
                    compute_speedups[name] = ratio
            if compute_speedups:
                fastest = max(compute_speedups, key=compute_speedups.get)
                print(f"Наибольшее отношение CPU/CUDA среди вычислений — "
                      f"{fastest} ({compute_speedups[fastest]:.2f}x).")
        del a, b
        if cuda_available:
            del a_cuda, b_cuda

    print("\nАнализ")
    print(
        "У матричного умножения много независимых вычислений, поэтому оно обычно "
        "лучше использует параллелизм GPU. Сложение, поэлементное умножение и сумма "
        "часто ограничены скоростью доступа к памяти.\n"
        "На малых объёмах запуск операций на GPU может стоить больше, чем сама "
        "работа на CPU. При росте матриц эта доля обычно уменьшается. Здесь меняются "
        "и размеры матриц, и число матриц в пакете, поэтому влияют оба параметра.\n"
        "Транспонирование создаёт представление с другим порядком осей. Оно не "
        "копирует данные, поэтому отношение замеров близко к погрешности таймера.\n"
        "Копирование между CPU и CUDA занимает время. Оно выполнено перед замерами "
        "операций. Если каждый раз переносить входы и возвращать результат, "
        "общее ускорение может уменьшиться."
    )


if __name__ == "__main__":
    main()
