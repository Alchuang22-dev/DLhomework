"""SGD, Momentum, and Adam for the optimizer comparison."""
import torch

class BaseOptimizer:

    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = float(lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def check_gradients(self):
        if any((p.grad is None for p in self.params)):
            raise ValueError('Every assessed parameter must have a gradient tensor')

class SGD(BaseOptimizer):

    @torch.no_grad()
    def step(self):
        self.check_gradients()
        for p in self.params:
            p.add_(p.grad, alpha=-self.lr)

class Momentum(BaseOptimizer):

    def __init__(self, params, lr, momentum=0.9):
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self.velocity = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.check_gradients()
        for p, v in zip(self.params, self.velocity):
            v.mul_(self.momentum).add_(p.grad)
            p.add_(v, alpha=-self.lr)

class Adam(BaseOptimizer):

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-08):
        super().__init__(params, lr)
        self.betas = tuple(betas)
        self.eps = float(eps)
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.u = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        """Apply one bias-corrected Adam update to all parameters."""
        self.check_gradients()
        self.t += 1
        beta1, beta2 = self.betas
        first_bias_correction = 1 - beta1 ** self.t
        second_bias_correction = 1 - beta2 ** self.t
        for param, first, second in zip(self.params, self.m, self.u):
            grad = param.grad
            first.mul_(beta1).add_(grad, alpha=1 - beta1)
            second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            mean = first / first_bias_correction
            variance = second / second_bias_correction
            param.addcdiv_(mean, variance.sqrt() + self.eps, value=-self.lr)

def make_optimizer(params, name, lr=None):
    if name == 'sgd':
        return SGD(params, 0.05 if lr is None else lr)
    if name == 'momentum':
        return Momentum(params, 0.01 if lr is None else lr)
    if name == 'adam':
        return Adam(params, 0.001 if lr is None else lr)
    raise ValueError(name)
