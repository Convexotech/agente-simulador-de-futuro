"""Gera o hash da senha do admin (a senha em si nunca é salva).  Uso: python make_admin_hash.py"""
import getpass
import sys

import auth

pw = getpass.getpass("Nova senha do admin: ")
if len(pw) < 12:
    sys.exit("Use pelo menos 12 caracteres.")
if pw != getpass.getpass("Repita a senha: "):
    sys.exit("As senhas não conferem.")
print("\nCole em .streamlit/secrets.toml (ou exporte como variável de ambiente):\n")
print('ADMIN_USER = "be"')
print(f'ADMIN_PASSWORD_HASH = "{auth.hash_password(pw)}"')
