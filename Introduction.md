Welcome to the `torchsparks` wiki! This repository is a collection including useful `pytorch` tools in pure Python. 

## Tools 

### Recursive Padding: `torchsparks.utils.shapes.pad`

When writing the `collate_fn` for your `DataLoader`, you must be quite annoyed with padding the data to a fixed size. It's an error-prone and tedious task. Although `torch.nn.utils.rnn.pad_sequence` can help with tensor padding, it only accepts a `typing.List[torch.Tensor]`, which doesn't meet our requirements. 

Just imagine how troublesome it would be if we had tensors representing object features with varying lengths and different numbers of objects per frame, and we needed to pad them together. You would need to truncate or pad the data as necessary. 

```python
# `key_frames` is a list with length `batch_size`.
# Its elements are a list of key frames of the `i`-th videos.
# There videos have variant number of key frames. 
key_frames = [...]

object_detection_results = []
for sample_index in range(batch_size):
    with torch.no_gard():
        # Use Faster-RCNN detect objects in key frames. 
        # It returns a list (length=`len(key_frames[batch_index])`) of dict with keys: "scores", "labels" and "boxes". 
        # Their values are tensors with shape: `(num_objects,)`, `(num_objects,)` and `(num_objects, 4)`. 
        object_detection_results.append(faster_rcnn_model(torch.stack(key_frames[batch_index])))

# Elements with variant length :(
# They have variant length of videos and number of objects. 
object_features = [
    [
        [
            # Following method will extract object image's visual features. 
            extract_object_feature(
                key_frames[sample_index][key_frame_index], 
                object_detection_results[sample_index][key_frame_index]["boxes"][object_index]
            )
            for object_index in range(len(object_detection_results[sample_index][key_frame_index]["boxes"]))
        ]
        for key_frame_index in range(len(key_frames[batch_index]))
    ]
    for sample_index in range(batch_size)
]
```

However, to pad it to a tensor, here you only need to do the following:

```python
object_features, object_lens = torchsparks.utils.shapes.pad(
    object_features, [batch_size, "max", max_num_objects], need_len=True
)
```

The `object_features`'s shape is `(batch_size, A, max_num_objects)`, where `A` is `max(len(f) for f in key_frames)` (depends on batch). The `object_lens`'s shape is `(batch_size, A,)`, where `object_lens[i, j]` is the number of objects in the `j`-th key frame of the `i`-th videos. 

Our tool knows that the following dimensions (object's visual feature dimension) are the same, so it ignored them. You can use parameter `len_dimensions` to specify a fixed depth. 

You can even do it like this:

```python
padded_data, padded_len = torchsparks.utils.shapes.pad([
   torch.ones(2, 2, 100) * 1,
   [
       torch.ones(2, 100) * 2,
       torch.ones(2, 100) * 3
   ],
   [],
   [
       torch.ones(3, 100) * 4,
       torch.ones(2, 100) * 5,
       torch.ones(2, 100) * 6
   ]
], [6])
```

And the shape of `padded_data` will be `(6, 3, 3, 100)`, where `6` is specified value. 

There are many custom settings for padding, see [`torchsparks.utils.shapes.pad`](https://github.com/chuanwise/torchsparks/blob/main/torchsparks/utils/shapes.py) for details. 