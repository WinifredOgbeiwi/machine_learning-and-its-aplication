# Lab 5: scalar Value node + autograd

import math


class Value:
  def __init__(self, data, parents=(), op=""):
    self.data = float(data)
    self.grad = 0.0
    self._parents = tuple(parents)
    self._backward = lambda: None
    self.op = op

  def __repr__(self):
    return f"Value({self.data:.4f})"

  def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), "+")

    def _backward():
      self.grad += out.grad
      other.grad += out.grad

    out._backward = _backward
    return out

  def __radd__(self, other):
    return self + other

  def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), "*")

    def _backward():
      self.grad += other.data * out.grad
      other.grad += self.data * out.grad

    out._backward = _backward
    return out

  def __rmul__(self, other):
    return self * other

  def __neg__(self):
    return self * -1

  def __sub__(self, other):
    return self + (-other)

  def __truediv__(self, other):
    return self * (other ** -1)

  def __pow__(self, p):
    out = Value(self.data ** p, (self,), f"**{p}")

    def _backward():
      self.grad += p * (self.data ** (p - 1)) * out.grad

    out._backward = _backward
    return out

  def relu(self):
    out = Value(max(self.data, 0.0), (self,), "relu")

    def _backward():
      self.grad += (out.data > 0) * out.grad

    out._backward = _backward
    return out

  def exp(self):
    out = Value(math.exp(self.data), (self,), "exp")

    def _backward():
      self.grad += out.data * out.grad

    out._backward = _backward
    return out

  def log(self):
    out = Value(math.log(self.data), (self,), "log")

    def _backward():
      self.grad += (1 / self.data) * out.grad

    out._backward = _backward
    return out

  def sigmoid(self):
    return (1 + (-self).exp()) ** -1

  def backward(self):
    order, seen = [], set()

    def build(v):
      if v not in seen:
        seen.add(v)
        for p in v._parents:
          build(p)
        order.append(v)

    build(self)
    self.grad = 1.0
    for v in reversed(order):
      v._backward()
