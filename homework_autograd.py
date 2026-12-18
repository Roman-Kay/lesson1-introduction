import torch


def mean_squared_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Усреднить квадраты ошибок для двух непустых тензоров одной формы."""
    if prediction.shape != target.shape or prediction.numel() == 0:
        raise ValueError("Прогноз и цель должны быть непустыми и иметь одинаковую форму.")
    if not prediction.is_floating_point() or prediction.dtype != target.dtype:
        raise TypeError("Прогноз и цель должны иметь один вещественный тип.")
    if prediction.device != target.device:
        raise ValueError("Прогноз и цель должны находиться на одном устройстве.")
    return (prediction - target).square().mean()


def main() -> None:
    """Вычислить градиенты в заданиях 2.1–2.3 и сверить их с формулами."""
    print("2.1. Частные производные трёх переменных")
    x = torch.tensor(1.0, requires_grad=True)
    y = torch.tensor(2.0, requires_grad=True)
    z = torch.tensor(3.0, requires_grad=True)
    value = x.square() + y.square() + z.square() + 2 * x * y * z
    # производные 
    value.backward()
    with torch.no_grad():
        expected = (2 * x + 2 * y * z, 2 * y + 2 * x * z, 2 * z + 2 * x * y)
    gradients = (x.grad, y.grad, z.grad)
    torch.testing.assert_close(gradients, expected)
    
    print(f"f = {value.item():g}, df/dx = {x.grad.item():g}, "
          f"df/dy = {y.grad.item():g}, df/dz = {z.grad.item():g}")

    print("\n2.2. Градиенты MSE по w и b")
    inputs = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([3.0, 5.0, 7.0])
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    prediction = w * inputs + b
    loss = mean_squared_error(prediction, target)
    loss.backward()
    with torch.no_grad():
        error = prediction - target
        expected_w = 2 * (error * inputs).mean()
        expected_b = 2 * error.mean()
    torch.testing.assert_close(loss, torch.tensor(29 / 3))
    torch.testing.assert_close((w.grad, b.grad), (expected_w, expected_b))
    print(f"Прогноз = {prediction.tolist()}, цель = {target.tolist()}")
    print(f"MSE = {loss.item():.4f}, dMSE/dw = {w.grad.item():.4f}, "
          f"dMSE/db = {b.grad.item():.4f}")

    print("\n2.3. Цепное правило")
    x = torch.tensor(2.0, requires_grad=True)
    value = torch.sin(x.square() + 1)
    gradient, = torch.autograd.grad(value, x, retain_graph=True)
    value.backward()
    with torch.no_grad():
        expected = 2 * x * torch.cos(x.square() + 1)
    torch.testing.assert_close(gradient, x.grad)
    torch.testing.assert_close(gradient, expected)
    print(f"df/dx через autograd.grad = {gradient.item():.6f}, "
          f"вручную = {expected.item():.6f}")


if __name__ == "__main__":
    main()
