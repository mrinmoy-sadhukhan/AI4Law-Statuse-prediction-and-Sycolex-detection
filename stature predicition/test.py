import ssl

for store in ["ROOT", "CA", "MY"]:
    print(f"\nChecking {store}")

    certs = ssl.enum_certificates(store)

    for i, (cert, encoding, trust) in enumerate(certs):
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.load_verify_locations(cadata=cert)
        except Exception as e:
            print(f"\nBad certificate in {store}")
            print(f"Index: {i}")
            print(f"Encoding: {encoding}")
            print(e)
            raise