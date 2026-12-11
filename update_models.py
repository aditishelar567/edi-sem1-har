with open(r'C:\Users\aditi\EDI_SEM1\ml\models.py', 'r', encoding='utf-8') as f:
    text = f.read()

old_block = """        return {
            "logits": fused_logits,
            "logits_acc": logits_acc,
            "logits_gyro": logits_gyro,
            "alpha": alpha,
            "beta": beta
        }"""

new_block = """        return {
            "logits": fused_logits,
            "logits_acc": logits_acc,
            "logits_gyro": logits_gyro,
            "alpha": alpha,
            "beta": beta,
            "both_out": both_out,
            "outage_detected": both_out
        }"""

if old_block in text:
    text = text.replace(old_block, new_block)
    with open(r'C:\Users\aditi\EDI_SEM1\ml\models.py', 'w', encoding='utf-8') as f:
        f.write(text)
    print("[+] Successfully updated ml/models.py with outage detection fields!")
else:
    print("[!] Target block already updated or not found.")
