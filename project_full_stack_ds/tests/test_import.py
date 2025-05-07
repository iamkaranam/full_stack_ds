def test_package_import():
    try:
        import project_full_stack_ds # noqa : F401
    except ImportError:
        assert False, "Package could not be imported"
