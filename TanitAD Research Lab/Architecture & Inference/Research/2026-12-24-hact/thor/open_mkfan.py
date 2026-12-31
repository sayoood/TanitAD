import re, sys
s = open(sys.argv[1]).read(); o = open(sys.argv[2]).read(); m = re.search(r"(?ms)^one\(\) \{.*?9>&-; \}\n", s); assert m and "YIELD_SIM" in m.group(0); open(sys.argv[2], "w", newline="\n").write(o.replace("ONE\n", m.group(0)))
