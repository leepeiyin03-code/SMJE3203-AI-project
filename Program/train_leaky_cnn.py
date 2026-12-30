"""Same grouped nine-signal CNN, with Leaky ReLU instead of ReLU.

--check uses toy data only. --run starts manual grouped development training.
Original model exports and input datasets are never overwritten.
"""
import argparse
import numpy as np
import compare_cnn as grouped
from train_temporal_cnn import TemporalCNN

# EDIT HERE. Fixed original recipe except for the hidden activation.
SETTINGS = {
    'dataset': 'cleaned_10', 'seeds': [7, 21, 42],
    'epoch_candidates': [40, 100, 200, 300],
    'batch_size': 64, 'threshold': .50,
    'output': 'Results/leaky_relu_cnn/grouped_runs',
}
RECIPE = {
    'learning_rate': .003, 'alpha': .1,
    'filters': 4, 'kernel_size': 3,
    'activation': 'leaky_relu', 'negative_slope': .01,
}


def toy_checks():
    model = TemporalCNN(2, 7, dict(RECIPE, batch_size=64))
    np.testing.assert_allclose(model.activate(np.array([-2.,0.,3.])), [-.02,0.,3.])
    np.testing.assert_allclose(model.activation_gradient(np.array([-2.,0.,3.])), [.01,.01,1.])
    values = np.random.default_rng(4).normal(size=(3,10,2))
    labels = np.array([0,1,0])
    logits, (_,z,_) = model.forward(values)
    assert logits.shape == (3,1) and z.shape == (3,8,4)
    assert np.any(z < 0) and np.any(z > 0) and np.min(np.abs(z)) > 1e-5
    _, gradients = model.loss_gradients(values, labels, 9)
    maximum = 0.
    for parameter, gradient in zip(model.parameters, gradients):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original+1e-6
            plus = model.loss_gradients(values,labels,9)[0]
            parameter[index] = original-1e-6
            minus = model.loss_gradients(values,labels,9)[0]
            parameter[index] = original
            error = abs((plus-minus)/2e-6-gradient[index])
            maximum = max(maximum,error)
            assert error < 1e-6
    # Restore exported parameters into a fresh model, without fitting.
    loaded = TemporalCNN(2,0,dict(RECIPE,batch_size=64))
    loaded.parameters = [np.array(p.tolist()) for p in model.parameters]
    np.testing.assert_array_equal(loaded.predict(values),model.predict(values))
    # Missing activation metadata still gives the unchanged original ReLU.
    old = TemporalCNN(2,7,dict(learning_rate=.003,alpha=.1,filters=4,kernel_size=3,batch_size=64))
    np.testing.assert_array_equal(old.activate(z), np.maximum(z,0))
    assert old.activation == 'relu'
    print(f'Toy Leaky ReLU, mixed-sign gradients, shapes and export checks passed; maximum gradient error {maximum:.3g}.')
    print('No CNC data loaded or training run.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true')
    action.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.check:
        toy_checks()
    elif args.run:
        # Explicit settings prevent earlier edits to comparison defaults leaking in.
        grouped.SETTINGS.clear()
        grouped.SETTINGS.update(SETTINGS)
        grouped.RECIPE.clear()
        grouped.RECIPE.update(RECIPE)
        grouped.main()
    else:
        parser.print_help()
