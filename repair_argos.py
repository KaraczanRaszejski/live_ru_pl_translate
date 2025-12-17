import os
import shutil
import argostranslate.package as pkg


def main():
    print("== Naprawa modeli Argos: ru->en oraz en->pl ==")

    installed = pkg.get_installed_packages()
    print("\nZainstalowane pakiety:")
    for p in installed:
        print(f" - {p.from_code} -> {p.to_code} @ {p.package_path}")

    # Usuwamy TYLKO ru->en oraz en->pl
    to_fix = [("ru", "en"), ("en", "pl")]

    print("\nUsuwam stare katalogi modeli ru->en / en->pl (jeśli istnieją)...")
    for p in installed:
        if (p.from_code, p.to_code) in to_fix:
            path = p.package_path
            if path and os.path.exists(path):
                print(f"  - kasuję {p.from_code}->{p.to_code} : {path}")
                shutil.rmtree(path, ignore_errors=True)

    print("\nAktualizuję listę dostępnych pakietów...")
    pkg.update_package_index()
    available = pkg.get_available_packages()

    # Ponownie instalujemy ru->en i en->pl
    for (fc, tc) in to_fix:
        matches = [p for p in available if p.from_code == fc and p.to_code == tc]
        if not matches:
            print(f"!!! Nie znalazłem pakietu {fc}->{tc} w indeksie Argos.")
            continue

        pack = matches[0]
        print(f"\n⬇️  Pobieram pakiet {fc}->{tc} (from_code={pack.from_code}, to_code={pack.to_code})...")
        downloaded_path = pack.download()
        print(f"   Zainstaluję z pliku: {downloaded_path}")
        pkg.install_from_path(downloaded_path)
        print(f"   ✔ Zainstalowano {fc}->{tc}")

    print("\nGotowe. Modele ru->en i en->pl zostały przeinstalowane.")


if __name__ == "__main__":
    main()
