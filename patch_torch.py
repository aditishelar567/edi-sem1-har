with open(r"C:\Users\aditi\AppData\Local\Programs\Python\Python314\Lib\site-packages\torch\__init__.py", "r", encoding="utf-8") as f:
    text = f.read()

target = "for dll in dlls:"
replacement = "for dll in dlls:\n            if 'torch_global_deps' in dll:\n                continue"

if target in text:
    text = text.replace(target, replacement, 1)
    with open(r"C:\Users\aditi\AppData\Local\Programs\Python\Python314\Lib\site-packages\torch\__init__.py", "w", encoding="utf-8") as f:
        f.write(text)
    print("[+] Successfully patched torch/__init__.py")
else:
    print("[-] Target not found")
