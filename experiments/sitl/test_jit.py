import casadi as ca

opti = ca.Opti()
x = opti.variable()
opti.minimize(x**2)

jit_flags = ["-O3"]
options = {}
options["expand"] = True
options["jit"] = True
options["jit_options"] = {"flags": jit_flags, "verbose": True}

opti.solver("ipopt", options)

try:
    sol = opti.solve()
    print("Success:", sol.value(x))
except Exception as e:
    print("Error:", e)
