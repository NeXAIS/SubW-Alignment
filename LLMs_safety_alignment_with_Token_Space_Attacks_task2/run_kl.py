from run_train import main


if __name__ == "__main__":
    import sys

    sys.argv = [sys.argv[0], "--method", "kl", *sys.argv[1:]]
    main()
