import argostranslate.package

print("Aktualizuję listę dostępnych pakietów...")
argostranslate.package.update_package_index()
available_packages = argostranslate.package.get_available_packages()

wanted_pairs = [("ru", "en"), ("en", "pl")]
installed = []

for from_code, to_code in wanted_pairs:
    pkg = next(
        (p for p in available_packages
         if p.from_code == from_code and p.to_code == to_code),
        None,
    )
    if not pkg:
        print(f"❌ Nie znaleziono pakietu {from_code}->{to_code}")
        continue

    print(f"⬇️  Pobieram i instaluję {from_code}->{to_code}: {pkg}")
    argostranslate.package.install_from_path(pkg.download())
    installed.append(f"{from_code}->{to_code}")

print("\nGotowe. Zainstalowane pakiety:", ", ".join(installed) or "brak")
